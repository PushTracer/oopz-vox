"""Unit tests for the Agora WebAudio dual-bus bridge and codec preferences."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from oopz_mus.config import BilibiliConfig

BRIDGE_HTML = Path(__file__).resolve().parents[1] / "src" / "oopz_mus" / "voice" / "assets" / "agora_bridge.html"


def _extract_bridge_script() -> str:
    html_text = BRIDGE_HTML.read_text(encoding="utf-8")
    m = re.search(r"<script>(.*)</script>", html_text, flags=re.DOTALL)
    if not m:
        raise AssertionError("Could not locate inline <script> in agora_bridge.html")
    return m.group(1)


_HARNESS_TEMPLATE = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

let destCount = 0;
let publishedTracks = [];
let activePublishTracks = [];
let failNextPublish = false;
let pcmSources = [];

class FakeWebSocket {
  static CONNECTING = 0;
  static OPEN = 1;
  static CLOSING = 2;
  static CLOSED = 3;
  constructor(url) {
    this.url = url;
    this.readyState = FakeWebSocket.OPEN;
    this.sent = [];
  }
  addEventListener() {}
  send(data) { this.sent.push(data); }
}

class FakeAudioContext {
  constructor() {
    this.state = "suspended";
    this.sampleRate = 48000;
    this.currentTime = 0;
  }
  async resume() {
    this.state = "running";
  }
  createGain() {
    return {
      gain: { value: 1, setTargetAtTime(v) { this.value = v; } },
      connect() {},
      disconnect() {},
    };
  }
  createDynamicsCompressor() {
    return {
      threshold: { value: 0 },
      knee: { value: 0 },
      ratio: { value: 1 },
      attack: { value: 0 },
      release: { value: 0 },
      connect() {},
      disconnect() {},
    };
  }
  createMediaElementSource() {
    return { connect() {}, disconnect() {} };
  }
  createBuffer(channels, length, sampleRate) {
    const chData = new Float32Array(length);
    return {
      numberOfChannels: channels,
      length,
      sampleRate,
      duration: length / sampleRate,
      getChannelData: () => chData,
    };
  }
  createBufferSource() {
    const node = {
      buffer: null,
      onended: null,
      startedAt: null,
      connect() {},
      disconnect() {},
      start(when) {
        this.startedAt = when;
        pcmSources.push(this);
      },
      stop() {},
    };
    return node;
  }
  createMediaStreamDestination() {
    const id = ++destCount;
    const track = {
      id,
      readyState: "live",
      stop() { this.readyState = "ended"; },
    };
    return {
      channelCount: 2,
      stream: { getAudioTracks: () => [track] },
      disconnect() {},
    };
  }
}

class FakeAudio {
  constructor() {
    this._listeners = {};
    this._src = "";
    this.readyState = 0;
    this.duration = 123;
    this.currentTime = 0;
  }
  addEventListener(ev, fn) {
    (this._listeners[ev] = this._listeners[ev] || []).push(fn);
  }
  removeEventListener(ev, fn) {
    this._listeners[ev] = (this._listeners[ev] || []).filter((f) => f !== fn);
  }
  set src(val) {
    this._src = val;
    this.readyState = 4;
    for (const fn of (this._listeners.canplay || [])) fn();
  }
  get src() { return this._src; }
  async play() { return; }
  pause() {}
  removeAttribute() {}
  load() {}
}

const sandbox = {
  console,
  setTimeout,
  clearTimeout,
  WebSocket: FakeWebSocket,
  URL: {
    createObjectURL: () => "blob:mock",
    revokeObjectURL: () => {},
  },
  Blob: class {},
  Audio: FakeAudio,
  btoa: (s) => Buffer.from(String(s), "binary").toString("base64"),
  atob: (s) => Buffer.from(String(s), "base64").toString("binary"),
  performance: { now: () => Date.now() },
  document: { head: { appendChild() {} }, createElement: () => ({}) },
  AgoraRTC: {
    createClient() {
      return {
        remoteUsers: [],
        on() {},
        async setClientRole() {},
        async join() { return 123456; },
        async leave() {},
        async publish(tracks) {
          if (failNextPublish) {
            failNextPublish = false;
            throw new Error("simulated transient publish error");
          }
          for (const t of tracks) {
            const mt = t.getMediaStreamTrack();
            if (!mt || mt.readyState !== "live") {
              throw new Error(`Published ended MediaStreamTrack (id=${mt && mt.id})`);
            }
            publishedTracks.push(mt);
            activePublishTracks.push(t);
          }
        },
        async unpublish(tracks) {
          activePublishTracks = activePublishTracks.filter((t) => !tracks.includes(t));
        },
      };
    },
    createCustomAudioTrack({ mediaStreamTrack }) {
      return {
        getMediaStreamTrack: () => mediaStreamTrack,
        close() {
          // Real Agora Web SDK stops the underlying MediaStreamTrack on close()
          mediaStreamTrack.stop();
        },
      };
    },
  },
};
sandbox.window = sandbox;
sandbox.AGORA_PUBLISH_WARMUP_MS = 25;
sandbox.AudioContext = FakeAudioContext;
sandbox.webkitAudioContext = FakeAudioContext;
sandbox.__oopzMusPlaybackEvent = () => {};
sandbox.__oopzMusSpeechEvent = () => {};
sandbox.__oopzMusRemoteUserEvent = () => {};

// Seed an open Agora signal WebSocket before executing bridge script? No, instantiate via hooked window.WebSocket after script load!
const scriptCode = fs.readFileSync(process.env.BRIDGE_JS_PATH, "utf8");
vm.runInNewContext(scriptCode, sandbox);
new sandbox.WebSocket("wss://edge.sd-rtn.com/ws");

(async () => {
  // 1. Join & play first song
  const joinRes = await sandbox.agoraJoin("app1", "tok1", "ch1", 123456);
  assert.strictEqual(joinRes.ok, true);
  await sandbox.agoraSetVoiceIdentity("oopz_bot", 123456);

  const play1 = await sandbox.agoraPlayAudio("http://127.0.0.1:9999/1.m4a");
  assert.strictEqual(play1.ok, true, JSON.stringify(play1));
  assert.strictEqual(play1.audioCtxState, "running");
  assert.strictEqual(play1.trackState, "live");
  assert.strictEqual(destCount, 1);

  // 2. Skip: stop stops & closes Agora track (marking dest #1 ended), next play must recreate a live dest!
  await sandbox.agoraStopAudio();
  assert.strictEqual(publishedTracks[0].readyState, "ended");

  const play2 = await sandbox.agoraPlayAudio("http://127.0.0.1:9999/2.m4a");
  assert.strictEqual(play2.ok, true, JSON.stringify(play2));
  assert.strictEqual(play2.trackState, "live");
  assert.strictEqual(destCount, 2);
  assert.strictEqual(publishedTracks[1].readyState, "live");

  // 3. TTS speak + stop + play next track
  await sandbox.agoraStopAudio();
  const tts1 = await sandbox.agoraSpeakUrl("http://127.0.0.1:9999/tts.mp3", 85, true, 0.25);
  assert.strictEqual(tts1.ok, true, JSON.stringify(tts1));
  assert.strictEqual(tts1.trackState, "live");
  await sandbox.agoraStopSpeech();

  const play3 = await sandbox.agoraPlayAudio("http://127.0.0.1:9999/3.m4a");
  assert.strictEqual(play3.ok, true, JSON.stringify(play3));
  assert.strictEqual(play3.trackState, "live");
  assert.strictEqual(sandbox.agoraGetStatus().musicDuckMultiplier, 1);

  // 4. Transient publish failure must NOT poison mixerPublishLock for future plays
  await sandbox.agoraStopAudio();
  failNextPublish = true;
  const playFail = await sandbox.agoraPlayAudio("http://127.0.0.1:9999/fail.m4a");
  assert.strictEqual(playFail.ok, false);

  const play4 = await sandbox.agoraPlayAudio("http://127.0.0.1:9999/4.m4a");
  assert.strictEqual(play4.ok, true, JSON.stringify(play4));
  assert.strictEqual(play4.trackState, "live");

  // 5. Tier 1.1 prewarm + Tier 2 seamless queued speech playback
  await sandbox.agoraStopAudio();
  const prewarm = await sandbox.agoraPrewarmSpeech();
  assert.strictEqual(prewarm.ok, true, JSON.stringify(prewarm));
  assert.strictEqual(prewarm.justPublished, true);

  const s1 = await sandbox.agoraSpeakUrl("http://127.0.0.1:9999/sent1.wav", 85, true, 0.25, "turn-1");
  assert.strictEqual(s1.ok, true, JSON.stringify(s1));
  const s2 = await sandbox.agoraEnqueueSpeechUrl("http://127.0.0.1:9999/sent2.wav", 85, true, 0.25, "turn-1");
  assert.strictEqual(s2.ok, true, JSON.stringify(s2));
  assert.strictEqual(s2.queued, true);
  assert.strictEqual(s2.queueLength, 1);

  await sandbox.agoraStopSpeech();
  assert.strictEqual(sandbox.agoraGetStatus().isSpeaking, false);
  assert.strictEqual(sandbox.agoraGetStatus().musicDuckMultiplier, 1);

  // 6. Plan B: Continuous WebAudio PCM16 streaming (CosyVoice2 native stream=True)
  const pcmStart = await sandbox.agoraStartPcmStream(24000, 85, true, 0.25, "pcm-1");
  assert.strictEqual(pcmStart.ok, true, JSON.stringify(pcmStart));
  assert.strictEqual(sandbox.agoraGetStatus().isSpeaking, true);
  assert.strictEqual(sandbox.agoraGetStatus().musicDuckMultiplier, 0.25);

  const b64Chunk = Buffer.alloc(4800).toString("base64"); // 100ms @ 24kHz Int16
  const c1 = sandbox.agoraPushPcmChunk(b64Chunk, "pcm-1");
  const c2 = sandbox.agoraPushPcmChunk(b64Chunk, "pcm-1");
  assert.strictEqual(c1.ok, true);
  assert.strictEqual(c2.ok, true);
  assert(c2.scheduledAt >= c1.scheduledAt + c1.duration - 1e-6, "chunk 2 must schedule gaplessly after chunk 1");
  sandbox.agoraFinishPcmStream("pcm-1");

  // Simulate both WebAudio buffer sources finishing -> music ducking lifts cleanly
  for (const s of pcmSources) {
    if (typeof s.onended === "function") s.onended();
  }
  assert.strictEqual(sandbox.agoraGetStatus().isSpeaking, false);
  assert.strictEqual(sandbox.agoraGetStatus().musicDuckMultiplier, 1);
  await sandbox.agoraStopSpeech();

  console.log(JSON.stringify({ ok: true, destCount, publishedCount: publishedTracks.length }));
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""


class TestVoiceBridgeAndCodec(unittest.TestCase):
    def test_bilibili_codec_avoids_dolby_by_default(self) -> None:
        fmt = BilibiliConfig().yt_dlp_format
        self.assertLess(fmt.index("acodec^=mp4a"), fmt.index("ext=m4a"))
        self.assertIn("acodec=opus", fmt)

    def test_agora_bridge_recreates_live_destination_after_stop_skip_and_publish_error(self) -> None:
        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("node runtime is not available")

        script_code = _extract_bridge_script()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            bridge_js = tmp_dir / "bridge.js"
            bridge_js.write_text(script_code, encoding="utf-8")

            env = {**os.environ, "BRIDGE_JS_PATH": str(bridge_js)}
            proc = subprocess.run(
                [node_bin, "--input-type=commonjs", "-"],
                input=_HARNESS_TEMPLATE,
                capture_output=True,
                text=True,
                env=env,
                timeout=15,
            )
            self.assertEqual(
                proc.returncode,
                0,
                msg=f"Node bridge harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
            summary = json.loads(proc.stdout.strip().splitlines()[-1])
            self.assertTrue(summary["ok"])
            self.assertGreaterEqual(summary["destCount"], 7)
            self.assertEqual(summary["publishedCount"], 7)

    def test_downsample_anti_aliasing_filter(self) -> None:
        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("node runtime is not available")

        script_code = _extract_bridge_script()
        filter_check_js = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const sandbox = {
  console, setTimeout, clearTimeout,
  WebSocket: class { static CONNECTING=0; static OPEN=1; static CLOSING=2; static CLOSED=3; },
  URL: {}, Blob: class {}, Audio: class {},
  btoa: (s) => Buffer.from(String(s), "binary").toString("base64"),
  atob: (s) => Buffer.from(String(s), "base64").toString("binary"),
  performance: { now: () => Date.now() },
  document: {},
};
sandbox.window = sandbox;
vm.runInNewContext(fs.readFileSync(process.env.BRIDGE_JS_PATH, "utf8"), sandbox);

function makeTone(freqHz, amp, len, rate) {
  const arr = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    arr[i] = amp * Math.sin(2 * Math.PI * freqHz * i / rate);
  }
  return arr;
}
function rmsNorm(int16Arr) {
  let sum = 0;
  for (let i = 0; i < int16Arr.length; i++) {
    const v = int16Arr[i] / 32768;
    sum += v * v;
  }
  return Math.sqrt(sum / int16Arr.length);
}

const n = 4800; // 100ms at 48kHz
const amp = 0.5;
const speechTone = makeTone(440, amp, n, 48000);
const aliasTone = makeTone(16000, amp, n, 48000);

const inRms = amp / Math.sqrt(2);
const outSpeech = sandbox.downsampleToInt16(speechTone, 48000, 16000);
const outAlias = sandbox.downsampleToInt16(aliasTone, 48000, 16000);

const speechRatio = rmsNorm(outSpeech) / inRms;
const aliasRatio = rmsNorm(outAlias) / inRms;
assert(speechRatio > 0.90, `speech 440Hz attenuated too much: ${speechRatio}`);
assert(aliasRatio < 0.05, `high-frequency 16kHz alias not attenuated enough: ${aliasRatio}`);
console.log(JSON.stringify({ speechRatio, aliasRatio }));
"""
        with tempfile.TemporaryDirectory() as tmp:
            bridge_js = Path(tmp) / "bridge.js"
            bridge_js.write_text(script_code, encoding="utf-8")
            env = {**os.environ, "BRIDGE_JS_PATH": str(bridge_js)}
            proc = subprocess.run(
                [node_bin, "--input-type=commonjs", "-"],
                input=filter_check_js,
                capture_output=True,
                text=True,
                env=env,
                timeout=15,
            )
            self.assertEqual(
                proc.returncode,
                0,
                msg=f"Node filter test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
            metrics = json.loads(proc.stdout.strip().splitlines()[-1])
            self.assertGreater(metrics["speechRatio"], 0.90)
            self.assertLess(metrics["aliasRatio"], 0.05)
