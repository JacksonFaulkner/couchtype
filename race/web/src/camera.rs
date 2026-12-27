//! Camera frames to the app over its WebSocket, hand points back. Same message as live/index.html sends.
use futures_channel::oneshot;
use js_sys::{Array, ArrayBuffer, DataView, Object, Reflect, Uint8Array};
use serde::Deserialize;
use std::{cell::RefCell, rc::Rc};
use wasm_bindgen::{prelude::*, JsCast};
use wasm_bindgen_futures::JsFuture;
use web_sys::{HtmlVideoElement, MediaStream, MediaStreamConstraints, MessageEvent, ReadableStream, ReadableStreamDefaultReader, RequestInit, Response, WebSocket};

// Not in web-sys without unstable flags
#[wasm_bindgen]
extern "C" {
    type MediaStreamTrackProcessor;
    #[wasm_bindgen(constructor, catch)]
    fn new(init: &Object) -> Result<MediaStreamTrackProcessor, JsValue>;
    #[wasm_bindgen(method, getter)]
    fn readable(this: &MediaStreamTrackProcessor) -> ReadableStream;

    type VideoFrame;
    #[wasm_bindgen(method, getter)]
    fn format(this: &VideoFrame) -> Option<String>;
    #[wasm_bindgen(method, getter)]
    fn timestamp(this: &VideoFrame) -> f64;
    #[wasm_bindgen(method, getter, js_name = visibleRect)]
    fn visible_rect(this: &VideoFrame) -> JsValue;
    #[wasm_bindgen(method, catch, js_name = allocationSize)]
    fn allocation_size(this: &VideoFrame, options: &Object) -> Result<u32, JsValue>;
    #[wasm_bindgen(method, catch, js_name = copyTo)]
    fn copy_to(this: &VideoFrame, to: &Uint8Array, options: &Object) -> Result<js_sys::Promise, JsValue>;
    #[wasm_bindgen(method)]
    fn close(this: &VideoFrame);
}

#[derive(Deserialize)]
pub struct Seen {
    pub t: f64,
    pub xy: Option<race_core::Hands>,
    pub lifted: bool,
    pub pinch: u32,
}

#[derive(Deserialize)]
struct Reply {
    race: Option<Seen>,
}

pub fn explain(e: &JsValue) -> String {
    e.dyn_ref::<js_sys::Error>().map(|e| String::from(e.message())).or_else(|| e.as_string()).unwrap_or_else(|| format!("{e:?}"))
}

fn object(pairs: &[(&str, JsValue)]) -> Object {
    let o = Object::new();
    for (k, v) in pairs {
        Reflect::set(&o, &(*k).into(), v).unwrap();
    }
    o
}

pub async fn post(path: &str, body: Option<&str>) -> Result<Vec<u8>, JsValue> {
    let init = RequestInit::new();
    init.set_method("POST");
    init.set_headers(&object(&[("X-Couch", "1".into())]));
    if let Some(b) = body {
        init.set_body(&b.into());
    }
    let r: Response = JsFuture::from(web_sys::window().unwrap().fetch_with_str_and_init(path, &init)).await?.dyn_into()?;
    if !r.ok() {
        return Err(format!("{path} {}", r.status()).into());
    }
    Ok(Uint8Array::new(&JsFuture::from(r.array_buffer()?).await?).to_vec())
}

pub async fn open(video: &HtmlVideoElement) -> Result<MediaStream, JsValue> {
    let ideal = |n: u32| JsValue::from(object(&[("ideal", n.into())]));
    let ask = MediaStreamConstraints::new();
    ask.set_audio(&false.into());
    ask.set_video(&object(&[("width", ideal(1920)), ("height", ideal(1080)), ("frameRate", ideal(60))]));
    let stream: MediaStream = JsFuture::from(web_sys::window().unwrap().navigator().media_devices()?.get_user_media_with_constraints(&ask)?).await?.dyn_into()?;
    video.set_src_object(Some(&stream));
    Ok(stream)
}

type Waiting = Rc<RefCell<Option<oneshot::Sender<Result<String, JsValue>>>>>;

struct Socket {
    ws: WebSocket,
    waiting: Waiting,
    _on: [Closure<dyn FnMut(MessageEvent)>; 3],
}

impl Socket {
    async fn connect() -> Result<Self, JsValue> {
        let port: u32 = web_sys::window().unwrap().location().port()?.parse().unwrap_or(8766);
        let ws = WebSocket::new(&format!("ws://127.0.0.1:{}", port + 1))?;
        let waiting: Waiting = Default::default();
        let answer = |what: fn(MessageEvent) -> Result<String, JsValue>| {
            let w = waiting.clone();
            Closure::<dyn FnMut(MessageEvent)>::new(move |e| {
                if let Some(tell) = w.borrow_mut().take() {
                    let _ = tell.send(what(e));
                }
            })
        };
        let on = [answer(|_| Ok(String::new())), answer(|e| e.data().as_string().ok_or_else(|| "odd answer".into())), answer(|_| Err("the app is not running".into()))];
        ws.set_onopen(Some(on[0].as_ref().unchecked_ref()));
        ws.set_onmessage(Some(on[1].as_ref().unchecked_ref()));
        ws.set_onclose(Some(on[2].as_ref().unchecked_ref()));
        let s = Self { ws, waiting, _on: on };
        s.answer().await?;
        Ok(s)
    }
    async fn answer(&self) -> Result<String, JsValue> {
        let (tell, told) = oneshot::channel();
        *self.waiting.borrow_mut() = Some(tell);
        told.await.unwrap_or_else(|_| Err("connection closed".into()))
    }
}

impl Drop for Socket {
    fn drop(&mut self) {
        self.ws.set_onopen(None);
        self.ws.set_onmessage(None);
        self.ws.set_onclose(None);
        let _ = self.ws.close();
    }
}

async fn send(frame: &VideoFrame, socket: &mut Option<Socket>, buf: &mut ArrayBuffer) -> Result<(Option<Seen>, f64, f64), JsValue> {
    let rect = frame.visible_rect();
    let side = |k: &str| Reflect::get(&rect, &k.into()).map(|v| v.as_f64().unwrap_or(0.0));
    let (w, h) = (side("width")?, side("height")?);
    let plain = frame.format().filter(|f| f == "NV12" || f == "I420");
    let options = if plain.is_some() { Object::new() } else { object(&[("format", "RGBA".into())]) };
    let size = frame.allocation_size(&options)?;
    if buf.byte_length() != size + 24 {
        *buf = ArrayBuffer::new(size + 24);
    }
    let head = DataView::new(buf, 0, 24);
    head.set_float64_endian(0, frame.timestamp() / 1000.0, true);
    head.set_uint32_endian(8, w as u32, true);
    head.set_uint32_endian(12, h as u32, true);
    for (i, b) in plain.as_deref().unwrap_or("RGBA").bytes().enumerate() {
        head.set_uint8(16 + i, b);
    }
    JsFuture::from(frame.copy_to(&Uint8Array::new_with_byte_offset(buf, 24), &options)?).await?;
    if socket.as_ref().is_none_or(|s| s.ws.ready_state() != WebSocket::OPEN) {
        *socket = Some(Socket::connect().await?);
    }
    let s = socket.as_ref().unwrap();
    s.ws.send_with_array_buffer(buf)?;
    let text = s.answer().await?;
    let reply: Reply = serde_json::from_str(&text).map_err(|e| JsValue::from(e.to_string()))?;
    Ok((reply.race, w, h))
}

/// Reads one frame after another for as long as the camera runs. The stream keeps only the newest frame while one is being read.
pub async fn run(stream: &MediaStream, mut each: impl FnMut(Result<(Option<Seen>, f64, f64), JsValue>)) -> Result<(), JsValue> {
    let tracks: Array = stream.get_video_tracks().unchecked_into();
    let processor = MediaStreamTrackProcessor::new(&object(&[("track", tracks.get(0)), ("maxBufferSize", 1.into())]))?;
    let reader: ReadableStreamDefaultReader = processor.readable().get_reader().unchecked_into();
    let (mut socket, mut buf) = (None, ArrayBuffer::new(0));
    loop {
        let got = JsFuture::from(reader.read()).await?;
        if Reflect::get(&got, &"done".into())?.is_truthy() {
            return Ok(());
        }
        let frame: VideoFrame = Reflect::get(&got, &"value".into())?.unchecked_into();
        let r = send(&frame, &mut socket, &mut buf).await;
        frame.close();
        let failed = r.is_err();
        each(r);
        if failed {
            socket = None;
            gloo_timers::future::TimeoutFuture::new(500).await;
        }
    }
}
