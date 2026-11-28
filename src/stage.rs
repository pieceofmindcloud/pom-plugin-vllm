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
//! - the earlier stage's frames come back as answers, in order: the later
//!   side keeps one empty request (a poll) waiting whenever none of its
//!   requests is in flight, and the earlier side answers a poll as soon as it
//!   has a frame (with whatever follows within a millisecond) and a request
//!   carrying frames at once, with the frames already there. So every frame
//!   of the earlier stage reaches the later one when it is written, also in
//!   the middle of a call that runs several steps (vLLM's warm-up). The link
//!   needs room for two requests in flight (a poll and a request).
//!
//! The intermediate tensors travel inside those frames as vLLM writes them,
//! in the deployment's wire type (`--pipeline-stream-wire-dtype`).

use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

/// vLLM stream frame kinds (`stream_pipeline.py`), for the tests.
#[cfg(test)]
const TENSORS: u8 = 1;
#[cfg(test)]
const BROADCAST: u8 = 2;
#[cfg(test)]
const CALL: u8 = 3;
#[cfg(test)]
const REPLY: u8 = 4;

/// How long an answer keeps gathering the frames that follow its first.
const GATHER: Duration = Duration::from_millis(1);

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
#[cfg(test)]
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
///
/// vLLM's stream protocol has no resumption: a stage serves one next stage
/// from its first call on. So a link holds one session at a time, and when a
/// session ends (the later stage left) or a new one opens (the later stage
/// came back while the old connection looked alive), the old session's
/// engine stream is closed: the earlier vLLM stage then stops, and the
/// engine manager starts it again on the same `inner` port (`take_lost`).
/// Before, the engine stream outlived its session and a later stage that
/// reconnected waited forever on an engine still bound to the dead one.
pub struct EarlierLink {
    pub port: u16,
    pub token: String,
    state: Arc<Mutex<LinkState>>,
}

#[derive(Default)]
struct LinkState {
    /// The open session: its number and its two streams (node, engine).
    current: Option<(u64, TcpStream, Option<TcpStream>)>,
    sessions: u64,
    /// A session ended since the last `take_lost`: the engine was told to stop.
    lost: bool,
    stopped: bool,
}

impl LinkState {
    fn close_current(&mut self) {
        if let Some((_, node, engine)) = self.current.take() {
            let _ = node.shutdown(Shutdown::Both);
            if let Some(engine) = engine {
                let _ = engine.shutdown(Shutdown::Both);
            }
            self.lost = true;
        }
    }
}

fn locked(state: &Mutex<LinkState>) -> std::sync::MutexGuard<'_, LinkState> {
    state.lock().unwrap_or_else(|poison| poison.into_inner())
}

impl EarlierLink {
    pub fn serve(inner: u16, token: String) -> Result<Self, String> {
        let listener = TcpListener::bind(("127.0.0.1", 0)).map_err(|error| error.to_string())?;
        let port = listener
            .local_addr()
            .map_err(|error| error.to_string())?
            .port();
        let state = Arc::new(Mutex::new(LinkState::default()));
        let (secret, shared) = (token.clone(), Arc::clone(&state));
        thread::Builder::new()
            .name("vllm-stage-link".into())
            .spawn(move || {
                for connection in listener.incoming().flatten() {
                    if locked(&shared).stopped {
                        return;
                    }
                    let (state, secret) = (Arc::clone(&shared), secret.clone());
                    thread::spawn(move || {
                        let _ = serve_node(connection, inner, &secret, &state);
                    });
                }
            })
            .map_err(|error| error.to_string())?;
        Ok(Self { port, token, state })
    }

    /// Whether a session ended since the last call: the earlier vLLM stage
    /// was told to stop and an exit of its process is expected.
    pub fn take_lost(&self) -> bool {
        std::mem::take(&mut locked(&self.state).lost)
    }
}

impl Drop for EarlierLink {
    fn drop(&mut self) {
        let mut state = locked(&self.state);
        state.stopped = true;
        state.close_current();
        drop(state);
        // Wakes the accept loop so it sees the flag and releases the port.
        let _ = TcpStream::connect(("127.0.0.1", self.port));
    }
}

fn serve_node(
    mut node: TcpStream,
    inner: u16,
    token: &str,
    state: &Arc<Mutex<LinkState>>,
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
    // This session replaces any other: the engine serves one next stage.
    let session = {
        let mut guard = locked(state);
        if guard.stopped {
            return Err(std::io::Error::other("stage link: stopped"));
        }
        guard.close_current();
        guard.sessions += 1;
        let session = guard.sessions;
        guard.current = Some((session, node.try_clone()?, None));
        session
    };
    let ends = |state: &Mutex<LinkState>| {
        let mut guard = locked(state);
        if guard
            .current
            .as_ref()
            .is_some_and(|(open, _, _)| *open == session)
        {
            guard.close_current();
        }
    };
    // A restarted engine listens again only once it has loaded.
    let connected = connect_retrying(inner, Instant::now() + Duration::from_secs(3600));
    let mut to_engine = match connected {
        Ok(stream) => stream,
        Err(error) => {
            ends(state);
            return Err(error);
        }
    };
    {
        let mut guard = locked(state);
        match guard.current.as_mut() {
            Some((open, _, engine)) if *open == session => *engine = Some(to_engine.try_clone()?),
            // Replaced while connecting: this engine stream is the dead session's.
            _ => {
                let _ = to_engine.shutdown(Shutdown::Both);
                return Err(std::io::Error::other("stage link: replaced"));
            }
        }
    }
    let result = relay_earlier(&mut node, &mut to_engine);
    ends(state);
    result
}

fn relay_earlier(node: &mut TcpStream, to_engine: &mut TcpStream) -> std::io::Result<()> {
    let mut from_engine = to_engine.try_clone()?;
    write_frame(node, &envelope(b'K', &[]))?;

    // The engine's frames, as it writes them.
    let (frame_tx, frame_rx) = channel::<Vec<u8>>();
    thread::spawn(move || {
        while let Ok(frame) = read_frame(&mut from_engine) {
            if frame_tx.send(frame).is_err() {
                break;
            }
        }
    });
    // Requests are read and delivered at once; answers go back in order: a
    // poll (true) waits for a frame, a request with frames takes what is there.
    let (poll_tx, poll_rx): (Sender<bool>, Receiver<bool>) = channel();
    let mut answers = node.try_clone()?;
    let writer = thread::spawn(move || -> std::io::Result<()> {
        for poll in poll_rx {
            let mut frames = Vec::new();
            if poll {
                match frame_rx.recv() {
                    Ok(frame) => frames.push(frame),
                    Err(_) => return Ok(()),
                }
            }
            let until = Instant::now() + if poll { GATHER } else { Duration::ZERO };
            loop {
                let left = until.saturating_duration_since(Instant::now());
                match frame_rx.recv_timeout(left) {
                    Ok(frame) => frames.push(frame),
                    Err(_) => break,
                }
            }
            write_frame(&mut answers, &envelope(b'U', &pack(&frames)))?;
        }
        Ok(())
    });
    while let Ok(request) = read_frame(node) {
        if request.len() < 2 || request[0] != KIND_BYTES || request[1] != b'D' {
            break;
        }
        let body = &request[2..];
        to_engine.write_all(body)?;
        if poll_tx.send(body.is_empty()).is_err() {
            break;
        }
    }
    drop(poll_tx);
    // The writer may wait on a frame the engine will never write: closing
    // the engine stream ends the reader, and with it the writer.
    let _ = to_engine.shutdown(Shutdown::Both);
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
    // The requests in flight; when none is, a poll goes out.
    let sender = Arc::new(Mutex::new((node.try_clone()?, 0usize)));
    let send = |sender: &Mutex<(TcpStream, usize)>, body: &[u8]| -> std::io::Result<()> {
        let mut guard = sender.lock().unwrap_or_else(|poison| poison.into_inner());
        guard.1 += 1;
        write_frame(&mut guard.0, &envelope(b'D', body))
    };
    send(&sender, &[])?;
    let answers_sender = Arc::clone(&sender);
    let answers = thread::spawn(move || -> std::io::Result<()> {
        loop {
            let answer = read_frame(&mut node)?;
            if answer.len() < 2 || answer[1] != b'U' {
                return Err(std::io::Error::other("stage link: bad answer"));
            }
            to_engine.write_all(&answer[2..])?;
            let mut guard = answers_sender
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            guard.1 = guard.1.saturating_sub(1);
            if guard.1 == 0 {
                guard.1 = 1;
                write_frame(&mut guard.0, &envelope(b'D', &[]))?;
            }
        }
    });
    while let Ok(frame) = read_frame(&mut from_engine) {
        send(&sender, &pack(&[frame]))?;
    }
    if let Ok(guard) = sender.lock() {
        let _ = guard.0.shutdown(Shutdown::Both);
    }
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
    fn packed_frames_come_back_one_by_one() {
        let frames = vec![frame(TENSORS, b"abc"), frame(REPLY, b"")];
        let packed = pack(&frames);
        let unpacked: Vec<Vec<u8>> = frames_in(&packed).into_iter().map(<[u8]>::to_vec).collect();
        assert_eq!(unpacked, frames);
    }

    /// The node's relay: posts each later request to the earlier side and
    /// writes the answers back, several requests in flight as the node does.
    fn node_relay(earlier_port: u16) -> u16 {
        let relay = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let relay_port = relay.local_addr().unwrap().port();
        thread::spawn(move || {
            let (mut later, _) = relay.accept().unwrap();
            let mut node = TcpStream::connect(("127.0.0.1", earlier_port)).unwrap();
            let mut answers_in = node.try_clone().unwrap();
            let mut answers_out = later.try_clone().unwrap();
            thread::spawn(move || {
                while let Ok(answer) = read_frame(&mut answers_in) {
                    if write_frame(&mut answers_out, &answer).is_err() {
                        break;
                    }
                }
            });
            while let Ok(request) = read_frame(&mut later) {
                write_frame(&mut node, &request).unwrap();
            }
        });
        relay_port
    }

    /// One call that runs two steps, as vLLM's warm-up does: each step's
    /// tensors must reach the later stage before its tokens come back, long
    /// before the call's reply.
    #[test]
    fn the_steps_inside_a_call_cross_before_its_reply() {
        let earlier_engine = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let inner = earlier_engine.local_addr().unwrap().port();
        thread::spawn(move || {
            let (mut stream, _) = earlier_engine.accept().unwrap();
            let call = read_frame(&mut stream).unwrap();
            assert_eq!(call[0], CALL);
            for step in [b"step-1", b"step-2"] {
                write_frame(&mut stream, &frame(TENSORS, step)).unwrap();
                let tokens = read_frame(&mut stream).unwrap();
                assert_eq!(tokens[0], BROADCAST);
            }
            write_frame(&mut stream, &frame(REPLY, b"ok")).unwrap();
        });
        let earlier = EarlierLink::serve(inner, "secret-token-0123".into()).unwrap();
        let inner_later = later_link(node_relay(earlier.port), "secret-token-0123".into()).unwrap();
        let mut later_engine = TcpStream::connect(("127.0.0.1", inner_later)).unwrap();
        later_engine
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        write_frame(&mut later_engine, &frame(CALL, b"compile_or_warm_up_model")).unwrap();
        for step in [b"step-1", b"step-2"] {
            assert_eq!(read_frame(&mut later_engine).unwrap(), frame(TENSORS, step));
            write_frame(&mut later_engine, &frame(BROADCAST, b"7")).unwrap();
        }
        assert_eq!(read_frame(&mut later_engine).unwrap(), frame(REPLY, b"ok"));
    }

    /// A later stage that reconnects: the old session's engine stream is
    /// closed (the vLLM stage stops) and the new session reaches the engine
    /// listening again, never the dead session's stream.
    #[test]
    fn a_later_stage_that_returns_gets_a_fresh_engine_stream() {
        let engine = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let inner = engine.local_addr().unwrap().port();
        let link = EarlierLink::serve(inner, "tok".into()).unwrap();
        let hello = |port: u16| {
            let mut node = TcpStream::connect(("127.0.0.1", port)).unwrap();
            node.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            write_frame(&mut node, &envelope(b'H', b"tok")).unwrap();
            assert_eq!(read_frame(&mut node).unwrap(), envelope(b'K', &[]));
            node
        };
        let first = hello(link.port);
        let (mut old_engine, _) = engine.accept().unwrap();
        old_engine
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        // The later stage comes back while the first connection still looks open.
        let mut second = hello_after_accept(&engine, link.port, &hello);
        let mut byte = [0u8; 1];
        assert_eq!(
            old_engine.read(&mut byte).unwrap(),
            0,
            "the old engine stream is closed"
        );
        assert!(link.take_lost());
        drop(first);
        let (mut new_engine, _) = second.1;
        write_frame(&mut second.0, &envelope(b'D', &pack(&[frame(CALL, b"x")]))).unwrap();
        assert_eq!(read_frame(&mut new_engine).unwrap(), frame(CALL, b"x"));
    }

    fn hello_after_accept(
        engine: &TcpListener,
        port: u16,
        hello: &dyn Fn(u16) -> TcpStream,
    ) -> (TcpStream, (TcpStream, std::net::SocketAddr)) {
        let (sender, receiver) = channel();
        let listener = engine.try_clone().unwrap();
        thread::spawn(move || sender.send(listener.accept().unwrap()).unwrap());
        let node = hello(port);
        (node, receiver.recv_timeout(Duration::from_secs(5)).unwrap())
    }
}
