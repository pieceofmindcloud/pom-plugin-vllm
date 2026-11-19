//! The link between two vLLM stages of a model split across machines.
//!
//! vLLM's stream pipeline (the fork's `vllm.distributed.stream_pipeline`)
//! joins adjacent stages by one full-duplex byte stream of frames: a
//! little-endian `u32` length, then the payload, whose first byte is its
//! kind. The POM carries a stage link as request and answer instead: every
//! frame the later stage's node posts gets exactly one answer frame
//! (`plugin_stage_link`). This module adapts one to the other, so the fork
//! stays free of POM code:
//!
//! - every POM frame is the envelope kind `1` (bytes as they are) and a tag:
//!   `H` + token opens the link (answered `K`), `D` + vLLM frames carries the
//!   later stage's frames back (answered `U` + the earlier stage's frames);
//! - an answer holds the earlier stage's frames up to its next *terminal*
//!   frame - the reply to a call (`REPLY`) or a step of a CPU all-reduce
//!   (`REDUCE_UP`), or the count of ranks before the later stage (`OFFSET`)
//!   - when the request carried something that produces one (a call, the
//!   all-reduce's way back or the startup's `OFFSET` question); a request of sampled tokens only
//!   (`BROADCAST`) is answered at once, empty.
//!
//! The intermediate tensors travel inside those frames as vLLM writes them,
//! in the deployment's wire type (`--pipeline-stream-wire-dtype`).

use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

/// vLLM stream frame kinds (`stream_pipeline.py`).
#[cfg(test)]
const TENSORS: u8 = 1;
#[cfg(test)]
const BROADCAST: u8 = 2;
const CALL: u8 = 3;
const REPLY: u8 = 4;
const REDUCE_UP: u8 = 5;
const REDUCE_DOWN: u8 = 6;
/// At startup: the later stage asks (empty), the earlier one answers the
/// count of ranks before the later stage.
const OFFSET: u8 = 7;

/// The POM envelope: the frame's bytes as they are.
const KIND_BYTES: u8 = 1;
const MAX_FRAME: usize = 64 << 20;

pub fn read_frame(stream: &mut impl Read) -> std::io::Result<Vec<u8>> {
    let mut head = [0u8; 4];
    stream.read_exact(&mut head)?;
    let length = u32::from_le_bytes(head) as usize;
    if length > MAX_FRAME {
        return Err(std::io::Error::other("stage frame too large"));
    }
    let mut body = vec![0u8; length];
    stream.read_exact(&mut body)?;
    Ok(body)
}

pub fn write_frame(stream: &mut impl Write, body: &[u8]) -> std::io::Result<()> {
    let mut frame = Vec::with_capacity(body.len() + 4);
    frame.extend_from_slice(&(body.len() as u32).to_le_bytes());
    frame.extend_from_slice(body);
    stream.write_all(&frame)
}

/// The vLLM frames packed in `bytes` (each `u32` length + payload).
fn frames_in(bytes: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut offset = 0;
    while offset + 4 <= bytes.len() {
        let length =
            u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap_or([0; 4])) as usize;
        offset += 4;
        if offset + length > bytes.len() {
            break;
        }
        out.push(&bytes[offset..offset + length]);
        offset += length;
    }
    out
}

fn pack(frames: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for frame in frames {
        out.extend_from_slice(&(frame.len() as u32).to_le_bytes());
        out.extend_from_slice(frame);
    }
    out
}

/// Whether the earlier stage answers these frames with a terminal frame.
fn expects_terminal(frames: &[&[u8]]) -> bool {
    frames
        .iter()
        .any(|frame| matches!(frame.first(), Some(&CALL) | Some(&REDUCE_DOWN) | Some(&OFFSET)))
}

fn is_terminal(frame: &[u8]) -> bool {
    matches!(frame.first(), Some(&REPLY) | Some(&REDUCE_UP) | Some(&OFFSET))
}

fn envelope(tag: u8, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len() + 2);
    out.push(KIND_BYTES);
    out.push(tag);
    out.extend_from_slice(body);
    out
}

fn connect_retrying(port: u16, deadline: Instant) -> std::io::Result<TcpStream> {
    loop {
        match TcpStream::connect(("127.0.0.1", port)) {
            Ok(stream) => {
                let _ = stream.set_nodelay(true);
                return Ok(stream);
            }
            Err(error) if Instant::now() >= deadline => return Err(error),
            Err(_) => thread::sleep(Duration::from_millis(300)),
        }
    }
}

/// The earlier stage's side: the node connects to `port` (loopback) with the
/// token; the frames go to the vLLM stage listening at `inner`.
pub struct EarlierLink {
    pub port: u16,
    pub token: String,
}

impl EarlierLink {
    pub fn serve(inner: u16, token: String) -> Result<Self, String> {
        let listener = TcpListener::bind(("127.0.0.1", 0)).map_err(|error| error.to_string())?;
        let port = listener
            .local_addr()
            .map_err(|error| error.to_string())?
            .port();
        let engine: Arc<Mutex<Option<TcpStream>>> = Arc::new(Mutex::new(None));
        let secret = token.clone();
        thread::Builder::new()
            .name("vllm-stage-link".into())
            .spawn(move || {
                for connection in listener.incoming().flatten() {
                    let engine = Arc::clone(&engine);
                    let secret = secret.clone();
                    thread::spawn(move || {
                        let _ = serve_node(connection, inner, &secret, &engine);
                    });
                }
            })
            .map_err(|error| error.to_string())?;
        Ok(Self { port, token })
    }
}

fn serve_node(
    mut node: TcpStream,
    inner: u16,
    token: &str,
    engine: &Arc<Mutex<Option<TcpStream>>>,
) -> std::io::Result<()> {
    let _ = node.set_nodelay(true);
    let hello = read_frame(&mut node)?;
    if hello.len() < 2
        || hello[0] != KIND_BYTES
        || hello[1] != b'H'
        || &hello[2..] != token.as_bytes()
    {
        let _ = node.shutdown(Shutdown::Both);
        return Err(std::io::Error::other("stage link: wrong token"));
    }
    let stream = {
        let mut slot = engine.lock().unwrap_or_else(|poison| poison.into_inner());
        if slot.is_none() {
            *slot = Some(connect_retrying(
                inner,
                Instant::now() + Duration::from_secs(3600),
            )?);
        }
        slot.as_ref().map(TcpStream::try_clone).transpose()?
    };
    let Some(mut to_engine) = stream else {
        return Err(std::io::Error::other("stage link: no engine"));
    };
    let mut from_engine = to_engine.try_clone()?;
    write_frame(&mut node, &envelope(b'K', &[]))?;

    // Requests are read and delivered at once; answers go back in order.
    let (expect_tx, expect_rx): (Sender<bool>, Receiver<bool>) = channel();
    let mut answers = node.try_clone()?;
    let writer = thread::spawn(move || -> std::io::Result<()> {
        for terminal in expect_rx {
            let mut frames = Vec::new();
            if terminal {
                loop {
                    let frame = read_frame(&mut from_engine)?;
                    let done = is_terminal(&frame);
                    frames.push(frame);
                    if done {
                        break;
                    }
                }
            }
            write_frame(&mut answers, &envelope(b'U', &pack(&frames)))?;
        }
        Ok(())
    });
    while let Ok(request) = read_frame(&mut node) {
        if request.len() < 2 || request[0] != KIND_BYTES || request[1] != b'D' {
            break;
        }
        let frames = frames_in(&request[2..]);
        let terminal = expects_terminal(&frames);
        to_engine.write_all(&request[2..])?;
        if expect_tx.send(terminal).is_err() {
            break;
        }
    }
    drop(expect_tx);
    let _ = writer.join();
    Ok(())
}

/// The later stage's side: vLLM connects to `inner` (loopback); its frames go
/// to the node's relay at `prev_port`, which carries them to the earlier stage.
pub fn later_link(prev_port: u16, token: String) -> Result<u16, String> {
    let listener = TcpListener::bind(("127.0.0.1", 0)).map_err(|error| error.to_string())?;
    let inner = listener
        .local_addr()
        .map_err(|error| error.to_string())?
        .port();
    thread::Builder::new()
        .name("vllm-stage-link".into())
        .spawn(move || {
            if let Ok((engine, _)) = listener.accept() {
                let _ = relay_later(engine, prev_port, &token);
            }
        })
        .map_err(|error| error.to_string())?;
    Ok(inner)
}

fn relay_later(engine: TcpStream, prev_port: u16, token: &str) -> std::io::Result<()> {
    let _ = engine.set_nodelay(true);
    let mut node = connect_retrying(prev_port, Instant::now() + Duration::from_secs(3600))?;
    write_frame(&mut node, &envelope(b'H', token.as_bytes()))?;
    let hello = read_frame(&mut node)?;
    if hello.len() < 2 || hello[1] != b'K' {
        return Err(std::io::Error::other("stage link refused"));
    }
    let mut from_engine = engine.try_clone()?;
    let mut to_engine = engine;
    let mut to_node = node.try_clone()?;
    let answers = thread::spawn(move || -> std::io::Result<()> {
        loop {
            let answer = read_frame(&mut node)?;
            if answer.len() < 2 || answer[1] != b'U' {
                return Err(std::io::Error::other("stage link: bad answer"));
            }
            to_engine.write_all(&answer[2..])?;
        }
    });
    while let Ok(frame) = read_frame(&mut from_engine) {
        write_frame(&mut to_node, &envelope(b'D', &pack(&[frame])))?;
    }
    let _ = to_node.shutdown(Shutdown::Both);
    let _ = answers.join();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(kind: u8, body: &[u8]) -> Vec<u8> {
        let mut out = vec![kind];
        out.extend_from_slice(body);
        out
    }

    #[test]
    fn calls_and_the_reduce_way_back_wait_for_a_terminal_and_tokens_do_not() {
        let call = frame(CALL, b"x");
        let tokens = frame(BROADCAST, b"t");
        let down = frame(REDUCE_DOWN, b"r");
        assert!(expects_terminal(&[call.as_slice()]));
        assert!(expects_terminal(&[down.as_slice()]));
        assert!(expects_terminal(&[frame(OFFSET, b"").as_slice()]));
        assert!(is_terminal(&frame(OFFSET, &[2, 0, 0, 0])));
        assert!(!expects_terminal(&[tokens.as_slice()]));
        assert!(is_terminal(&frame(REPLY, b"")) && is_terminal(&frame(REDUCE_UP, b"")));
        assert!(!is_terminal(&frame(TENSORS, b"")));
    }

    #[test]
    fn packed_frames_come_back_one_by_one() {
        let frames = vec![frame(TENSORS, b"abc"), frame(REPLY, b"")];
        let packed = pack(&frames);
        let unpacked: Vec<Vec<u8>> = frames_in(&packed).into_iter().map(<[u8]>::to_vec).collect();
        assert_eq!(unpacked, frames);
    }

    /// A fake earlier engine and a fake later engine joined through both
    /// halves of the link, with a request/answer relay between them that
    /// stands for the node.
    #[test]
    fn a_call_crosses_the_link_and_its_tensors_and_reply_come_back() {
        // The earlier vLLM stage: listens, answers a call with tensors + reply.
        let earlier_engine = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let inner = earlier_engine.local_addr().unwrap().port();
        thread::spawn(move || {
            let (mut stream, _) = earlier_engine.accept().unwrap();
            let call = read_frame(&mut stream).unwrap();
            assert_eq!(call[0], CALL);
            write_frame(&mut stream, &frame(TENSORS, b"hidden")).unwrap();
            write_frame(&mut stream, &frame(REPLY, b"ok")).unwrap();
            // Sampled tokens need no answer: the link answers them at once.
            let tokens = read_frame(&mut stream).unwrap();
            assert_eq!(tokens[0], BROADCAST);
        });
        let earlier = EarlierLink::serve(inner, "secret-token-0123".into()).unwrap();

        // The node's relay: posts each later frame, answers with one frame.
        let relay = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let relay_port = relay.local_addr().unwrap().port();
        let earlier_port = earlier.port;
        thread::spawn(move || {
            let (mut later, _) = relay.accept().unwrap();
            let mut node = TcpStream::connect(("127.0.0.1", earlier_port)).unwrap();
            while let Ok(request) = read_frame(&mut later) {
                write_frame(&mut node, &request).unwrap();
                let answer = read_frame(&mut node).unwrap();
                write_frame(&mut later, &answer).unwrap();
            }
        });

        let inner_later = later_link(relay_port, "secret-token-0123".into()).unwrap();
        let mut later_engine = TcpStream::connect(("127.0.0.1", inner_later)).unwrap();
        write_frame(&mut later_engine, &frame(CALL, b"execute_model")).unwrap();
        write_frame(&mut later_engine, &frame(BROADCAST, b"7")).unwrap();
        later_engine
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        assert_eq!(
            read_frame(&mut later_engine).unwrap(),
            frame(TENSORS, b"hidden")
        );
        assert_eq!(read_frame(&mut later_engine).unwrap(), frame(REPLY, b"ok"));
    }
}
