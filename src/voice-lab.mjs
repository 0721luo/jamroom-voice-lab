// JamRoom 姝屾洸鍚堟垚绠楁硶瀹為獙鍙帮紙鍗曟枃浠剁増锛?// 鍏ㄦ祦绋嬶細鍚堟垚娴嬭瘯姝屾洸 鈫?鍒嗙浼村/浜哄０ 鈫?鎻愬彇鍘熶汉澹版棆寰?鈫?璇荤敤鎴峰綍闊?//        鈫?鎸夐煶鍩熷垎閰嶆钀?鈫?PSOLA 閲嶅畾闊抽珮 鈫?浼村涓嶅彉銆佹浛鎹汉澹?鈫?瀵煎嚭 WAV 涓庢寚鏍?// 杩愯锛歯ode src/voice-lab.mjs
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '..');
const SAMPLES_DIR = ROOT;                 // 璇煶鏍锋湰鐩存帴鏀惧湪浠撳簱鏍圭洰褰?const OUT_DIR = path.join(ROOT, 'output'); // 杩愯浜х墿
const SR = 22050;


// ===========================================================================
// DSP 鍩虹锛欶FT銆丼TFT/ISTFT銆侀噸閲囨牱銆乄AV 璇诲啓
// ===========================================================================

// 绾?JS 鏁板瓧淇″彿澶勭悊鍩虹锛欶FT銆佺獥鍑芥暟銆丼TFT/ISTFT銆侀噸閲囨牱銆乄AV 璇诲啓銆?// 涓嶄緷璧栦换浣曠涓夋柟搴擄紝娴忚鍣ㄤ笌 Node 閮借兘鐩存帴璺戙€?
function nextPow2(n) {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

/** 鍘熷湴鍩?2 FFT銆俰nverse=true 鏃跺仛閫嗗彉鎹㈠苟褰掍竴鍖栥€?*/
function fft(re, im, inverse = false) {
  const n = re.length;
  // 浣嶅弽杞噸鎺?  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const tr = re[i]; re[i] = re[j]; re[j] = tr;
      const ti = im[i]; im[i] = im[j]; im[j] = ti;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (inverse ? 2 : -2) * Math.PI / len;
    const wr = Math.cos(ang);
    const wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k;
        const b = a + len / 2;
        const xr = re[b] * cr - im[b] * ci;
        const xi = re[b] * ci + im[b] * cr;
        re[b] = re[a] - xr; im[b] = im[a] - xi;
        re[a] += xr; im[a] += xi;
        const ncr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = ncr;
      }
    }
  }
  if (inverse) {
    for (let i = 0; i < n; i++) { re[i] /= n; im[i] /= n; }
  }
}

function hann(n) {
  const w = new Float32Array(n);
  for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1));
  return w;
}

/**
 * 鐭椂鍌呴噷鍙跺彉鎹€? * 杩斿洖 { frames: [{re, im}] 鎴?mag 鏁扮粍, frame, hop, window }
 */
function stft(x, { frame = 2048, hop = 512 } = {}) {
  const win = hann(frame);
  const n = Math.max(1, Math.floor((x.length - frame) / hop) + 1);
  const frames = [];
  for (let t = 0; t < n; t++) {
    const re = new Float32Array(frame);
    const im = new Float32Array(frame);
    const off = t * hop;
    for (let i = 0; i < frame; i++) {
      const s = off + i < x.length ? x[off + i] : 0;
      re[i] = s * win[i];
    }
    fft(re, im, false);
    frames.push({ re, im });
  }
  return { frames, frame, hop, window: win };
}

/** 閫嗙煭鏃跺倕閲屽彾鍙樻崲锛堥噸鍙犵浉鍔?+ 绐楀钩鏂瑰綊涓€鍖栵級銆?*/
function istft(st, { frame, hop, window }) {
  const n = st.frames.length * hop + frame;
  const out = new Float32Array(n);
  const norm = new Float32Array(n);
  for (let t = 0; t < st.frames.length; t++) {
    const { re, im } = st.frames[t];
    const re2 = Float32Array.from(re);
    const im2 = Float32Array.from(im);
    fft(re2, im2, true);
    const off = t * hop;
    for (let i = 0; i < frame; i++) {
      out[off + i] += re2[i] * window[i];
      norm[off + i] += window[i] * window[i];
    }
  }
  for (let i = 0; i < n; i++) if (norm[i] > 1e-6) out[i] /= norm[i];
  return out;
}

/** 绾挎€ф彃鍊奸噸閲囨牱锛堝鐢ㄤ笖蹇紱闇€瑕侀珮璐ㄩ噺鏃跺厛浣庨€氬啀鎻掑€硷級銆?*/
function resample(x, fromRate, toRate) {
  if (fromRate === toRate) return Float32Array.from(x);
  const ratio = fromRate / toRate;
  const n = Math.floor(x.length / ratio);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const pos = i * ratio;
    const i0 = Math.floor(pos);
    const frac = pos - i0;
    const a = x[i0] ?? 0;
    const b = x[i0 + 1] ?? a;
    out[i] = a + (b - a) * frac;
  }
  return out;
}

function rms(x) {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i] * x[i];
  return Math.sqrt(s / Math.max(1, x.length));
}

function peak(x) {
  let p = 0;
  for (let i = 0; i < x.length; i++) { const a = Math.abs(x[i]); if (a > p) p = a; }
  return p;
}

/** 涓€闃跺反鐗规矁鏂甫閫氾紙鍙屼簩闃讹級锛岀敤浜庢妸浜哄０棰戞鍗曠嫭鎷庡嚭鏉ュ仛闊抽珮妫€娴嬨€?*/
function bandpass(x, sampleRate, lowHz, highHz) {
  const out = new Float32Array(x.length);
  const apply = (type, freq, Q) => {
    const w0 = (2 * Math.PI * freq) / sampleRate;
    const alpha = Math.sin(w0) / (2 * Q);
    const cosw = Math.cos(w0);
    let b0, b1, b2;
    if (type === 'low') {
      b0 = (1 - cosw) / 2; b1 = 1 - cosw; b2 = (1 - cosw) / 2;
    } else {
      b0 = (1 + cosw) / 2; b1 = -(1 + cosw); b2 = (1 + cosw) / 2;
    }
    const a0 = 1 + alpha;
    const a1 = -2 * cosw;
    const a2 = 1 - alpha;
    let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    for (let i = 0; i < x.length; i++) {
      const xi = x[i];
      const y = (b0 * xi + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2) / a0;
      x2 = x1; x1 = xi; y2 = y1; y1 = y;
      out[i] = y;
    }
  };
  // 鍏堜綆閫氬啀楂橀€氾紝Q 鍙?0.707 淇濇寔骞冲潶
  const tmp = Float32Array.from(x);
  apply('low', highHz, 0.707);
  const lowpassed = Float32Array.from(out);
  apply('high', lowHz, 0.707);
  return Float32Array.from(out);
}

// ---------------- WAV 璇诲啓锛?6-bit PCM锛?----------------

function encodeWav(channels, sampleRate) {
  const numCh = channels.length;
  const numFrames = channels[0].length;
  const bytesPerSample = 2;
  const dataSize = numFrames * numCh * bytesPerSample;
  const buf = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buf);
  const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, numCh, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * numCh * bytesPerSample, true);
  view.setUint16(32, numCh * bytesPerSample, true);
  view.setUint16(34, 16, true);
  writeStr(36, 'data');
  view.setUint32(40, dataSize, true);
  let off = 44;
  for (let i = 0; i < numFrames; i++) {
    for (let c = 0; c < numCh; c++) {
      let v = channels[c][i];
      v = Math.max(-1, Math.min(1, v));
      view.setInt16(off, v < 0 ? v * 0x8000 : v * 0x7fff, true);
      off += 2;
    }
  }
  return new Uint8Array(buf);
}

function decodeWav(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const readStr = (off, len) => {
    let s = '';
    for (let i = 0; i < len; i++) s += String.fromCharCode(view.getUint8(off + i));
    return s;
  };
  if (readStr(0, 4) !== 'RIFF') throw new Error('涓嶆槸 WAV 鏂囦欢');
  let off = 12;
  let fmt = null;
  let dataOff = -1;
  let dataLen = 0;
  while (off + 8 <= view.byteLength) {
    const id = readStr(off, 4);
    const size = view.getUint32(off + 4, true);
    if (id === 'fmt ') {
      fmt = {
        format: view.getUint16(off + 8, true),
        channels: view.getUint16(off + 10, true),
        sampleRate: view.getUint32(off + 12, true),
        bits: view.getUint16(off + 22, true),
      };
    } else if (id === 'data') {
      dataOff = off + 8;
      dataLen = size;
      break;
    }
    off += 8 + size + (size % 2);
  }
  if (!fmt || dataOff < 0) throw new Error('WAV 缁撴瀯涓嶅畬鏁?);
  if (fmt.format !== 1 || fmt.bits !== 16) throw new Error(`浠呮敮鎸?16-bit PCM锛屽疄闄?format=${fmt.format} bits=${fmt.bits}`);
  const frames = Math.floor(dataLen / (fmt.channels * 2));
  const channels = Array.from({ length: fmt.channels }, () => new Float32Array(frames));
  let p = dataOff;
  for (let i = 0; i < frames; i++) {
    for (let c = 0; c < fmt.channels; c++) {
      channels[c][i] = view.getInt16(p, true) / 32768;
      p += 2;
    }
  }
  return { sampleRate: fmt.sampleRate, channels };
}

/** 杞檺骞咃紝閬垮厤鍙犲姞鍚庣垎闊炽€?*/
function softLimit(x, threshold = 0.85) {
  const out = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    const a = Math.abs(v);
    if (a <= threshold) out[i] = v;
    else out[i] = Math.sign(v) * (threshold + (1 - threshold) * Math.tanh((a - threshold) / (1 - threshold)));
  }
  return out;
}


// ===========================================================================
// 闊抽珮锛歒IN銆佽皭娉㈡樉钁楀害銆佷腑鍊兼护娉€佸～闅?// ===========================================================================

// 闊抽珮妫€娴嬶紙YIN锛変笌闊抽珮鏇茬嚎宸ュ叿銆?// YIN 鐨勪紭鐐规槸鎶楀櫔濂姐€佸璇磋瘽澹拌繖绉嶅甫鍏辨尟宄扮殑淇″彿涔熺ǔ瀹氥€?
/**
 * 鍗曞抚 YIN锛氳繑鍥?{ f0, confidence }锛屾棤澹拌繑鍥?{ f0: 0, confidence: 0 }銆? * 鍘熺悊锛氬厛绠楀樊鍒嗗嚱鏁?d(蟿)锛屽啀鍋氱疮绉潎鍊煎綊涓€鍖?d'(蟿)锛? * 鍙栫涓€涓綆浜庨槇鍊肩殑璋峰€硷紙閬垮厤鍙栧埌鍊嶉/鍗婇锛夈€? */
function yinFrame(frame, sampleRate, { threshold = 0.12, minF0 = 70, maxF0 = 900 } = {}) {
  const half = Math.floor(frame.length / 2);
  const minTau = Math.max(2, Math.floor(sampleRate / maxF0));
  const maxTau = Math.min(half - 1, Math.ceil(sampleRate / minF0));
  if (maxTau <= minTau) return { f0: 0, confidence: 0 };

  const diff = new Float32Array(maxTau + 1);
  for (let tau = 1; tau <= maxTau; tau++) {
    let s = 0;
    for (let i = 0; i < half; i++) {
      const d = frame[i] - frame[i + tau];
      s += d * d;
    }
    diff[tau] = s;
  }

  const cmnd = new Float32Array(maxTau + 1);
  cmnd[0] = 1;
  let running = 0;
  for (let tau = 1; tau <= maxTau; tau++) {
    running += diff[tau];
    cmnd[tau] = running > 0 ? (diff[tau] * tau) / running : 1;
  }

  // 鎵剧涓€涓綆浜庨槇鍊肩殑璋?  let tau = minTau;
  while (tau <= maxTau) {
    if (cmnd[tau] < threshold) {
      while (tau + 1 <= maxTau && cmnd[tau + 1] < cmnd[tau]) tau++;
      break;
    }
    tau++;
  }
  if (tau > maxTau || cmnd[tau] >= threshold) {
    // 鎵句笉鍒版槑鏄惧懆鏈燂細鍙栧叏灞€鏈€灏忥紝鑻ヤ粛寰堥珮鍒欏垽涓烘棤澹?    let best = minTau;
    for (let t = minTau; t <= maxTau; t++) if (cmnd[t] < cmnd[best]) best = t;
    if (cmnd[best] > 0.35) return { f0: 0, confidence: 0 };
    tau = best;
  }

  // 鎶涚墿绾挎彃鍊兼彁楂樼簿搴?  let refined = tau;
  if (tau > 1 && tau < maxTau) {
    const a = cmnd[tau - 1], b = cmnd[tau], c = cmnd[tau + 1];
    const denom = 2 * (2 * b - a - c);
    if (denom !== 0) refined = tau + (c - a) / denom;
  }
  const f0 = sampleRate / refined;
  if (f0 < minF0 || f0 > maxF0) return { f0: 0, confidence: 0 };
  return { f0, confidence: 1 - cmnd[tau] };
}

/**
 * 鏁存闊抽珮璺熻釜銆傝繑鍥為€愬抚鐨?f0 / confidence / voiced銆? * 鍙€夊厛鍋氬甫閫氾紙浜哄０棰戞锛夛紝鎻愰珮鍦ㄦ湁浼村鏃剁殑绋冲仴鎬с€? */
function pitchTrack(x, sampleRate, {
  frame = 2048, hop = 512, band = null, threshold = 0.12, minF0 = 70, maxF0 = 900,
} = {}) {
  const src = band ? bandpass(x, sampleRate, band[0], band[1]) : x;
  const n = Math.max(1, Math.floor((src.length - frame) / hop) + 1);
  const f0 = new Float32Array(n);
  const confidence = new Float32Array(n);
  const voiced = new Uint8Array(n);
  const buf = new Float32Array(frame);
  for (let t = 0; t < n; t++) {
    const off = t * hop;
    for (let i = 0; i < frame; i++) buf[i] = off + i < src.length ? src[off + i] : 0;
    const r = yinFrame(buf, sampleRate, { threshold, minF0, maxF0 });
    f0[t] = r.f0;
    confidence[t] = r.confidence;
    voiced[t] = r.f0 > 0 ? 1 : 0;
  }
  return { f0, confidence, voiced, hop, frame, hopSec: hop / sampleRate, sampleRate };
}

/** 涓€兼护娉紝鍘绘帀瀛ょ珛鐨勯煶楂樿烦鍙樸€?*/
function medianFilter(arr, k = 5) {
  const out = Float32Array.from(arr);
  const half = Math.floor(k / 2);
  const win = [];
  for (let i = 0; i < arr.length; i++) {
    win.length = 0;
    for (let j = Math.max(0, i - half); j <= Math.min(arr.length - 1, i + half); j++) {
      if (arr[j] > 0) win.push(arr[j]);
    }
    if (win.length) {
      win.sort((a, b) => a - b);
      out[i] = win[Math.floor(win.length / 2)];
    }
  }
  return out;
}

function hzToMidi(hz) {
  return hz > 0 ? 69 + 12 * Math.log2(hz / 440) : 0;
}

function midiToHz(midi) {
  return 440 * Math.pow(2, (midi - 69) / 12);
}

/** 鍦ㄩ煶楂樻洸绾夸笂鎸夋椂闂村彇鏍凤紙绾挎€ф彃鍊硷紝鏃犲０娈佃繑鍥?0锛夈€?*/
function f0At(track, tSec) {
  const idx = tSec / track.hopSec;
  const i0 = Math.floor(idx);
  if (i0 < 0 || i0 >= track.f0.length - 1) return track.f0[Math.min(Math.max(i0, 0), track.f0.length - 1)] || 0;
  const a = track.f0[i0];
  const b = track.f0[i0 + 1];
  if (a > 0 && b > 0) return a + (b - a) * (idx - i0);
  return idx - i0 < 0.5 ? a : b;
}

/**
 * 璋愭尝鏄捐憲搴﹂煶楂樿窡韪紙鐢ㄤ簬銆屾湁浼村鏃舵壘浜哄０銆嶏級銆? *
 * YIN 鍙湅鏃跺煙鍛ㄦ湡鎬э紝瀹规槗閿佸埌浼村閲屾洿寮虹殑浣庨煶/鍜屽鸡闊炽€? * 杩欓噷瀵规瘡涓€欓€夊熀棰戣绠楋細
 *   鏄捐憲搴?= 鍚勬璋愭尝澶勭殑棰戣氨骞呭害涔嬪拰
 *   鏄庝寒搴?= 400Hz 浠ヤ笂璋愭尝鑳介噺鍗犳瘮锛堜汉澹拌皭娉㈠垎甯冨箍锛屼即濂忎綆闊?鍜屽鸡闆嗕腑鍦ㄤ綆棰戯級
 *   寰楀垎 = 鏄捐憲搴?脳 (0.25 + 0.75 脳 鏄庝寒搴?
 * 鍐嶅仛鏃堕棿杩炵画鎬у钩婊戯紝閬垮厤閫愬抚涔辫烦銆? */
function salientPitchTrack(x, sampleRate, {
  frame = 2048, hop = 512, fmin = 90, fmax = 900, harmonics = 14, highBandHz = 400, topHz = 3600,
  minScore = 0.02, maxJumpSemitones = 4,
} = {}) {
  const binHz = sampleRate / frame;
  const cands = [];
  for (let c = 0; c <= 12 * Math.log2(fmax / fmin) / 0.1; c++) cands.push(fmin * Math.pow(2, (c * 0.1) / 12));
  const n = Math.max(1, Math.floor((x.length - frame) / hop) + 1);
  const f0 = new Float32Array(n);
  const score = new Float32Array(n);
  const mag = new Float32Array(frame / 2);
  const re = new Float32Array(frame);
  const im = new Float32Array(frame);
  const win = new Float32Array(frame);
  for (let i = 0; i < frame; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (frame - 1));

  const magAt = (hz) => {
    const pos = hz / binHz;
    const k = Math.floor(pos);
    if (k < 1 || k >= frame / 2 - 1) return 0;
    const frac = pos - k;
    return mag[k] * (1 - frac) + mag[k + 1] * frac;
  };

  for (let t = 0; t < n; t++) {
    const off = t * hop;
    let energy = 0;
    for (let i = 0; i < frame; i++) {
      const s = off + i < x.length ? x[off + i] : 0;
      re[i] = s * win[i];
      im[i] = 0;
      energy += s * s;
    }
    if (energy < 1e-7) { f0[t] = 0; score[t] = 0; continue; }
    fft(re, im, false);
    for (let k = 0; k < frame / 2; k++) mag[k] = Math.sqrt(re[k] * re[k] + im[k] * im[k]);

    let best = 0;
    let bestScore = 0;
    for (const f of cands) {
      let total = 0;
      let high = 0;
      for (let h = 1; h <= harmonics; h++) {
        const hz = h * f;
        if (hz >= topHz) break;
        const m = magAt(hz);
        total += m;
        if (hz >= highBandHz) high += m;
      }
      if (total <= 0) continue;
      const bright = high / total;
      const s = total * (0.25 + 0.75 * bright);
      if (s > bestScore) { bestScore = s; best = f; }
    }
    // 褰掍竴鍖栧緱鍒嗭紝渚夸簬鍒ゆ柇鏄惁鏈夊０
    const norm = bestScore / (Math.sqrt(energy) * frame * 0.5 + 1e-9);
    score[t] = norm;
    f0[t] = norm >= minScore ? best : 0;
  }

  // 鏃堕棿杩炵画鎬э細涓庝笂涓€甯х浉宸繃澶т笖寰楀垎娌℃湁鏄庢樉浼樺娍鏃讹紝娌跨敤涓婁竴甯?  const smoothed = Float32Array.from(f0);
  for (let t = 1; t < n; t++) {
    if (f0[t] <= 0) continue;
    const prev = smoothed[t - 1];
    if (prev > 0) {
      const jump = Math.abs(12 * Math.log2(f0[t] / prev));
      if (jump > maxJumpSemitones && score[t] < score[t - 1] * 1.3) smoothed[t] = prev;
    }
  }
  return { f0: medianFilter(smoothed, 5), score, hop, frame, hopSec: hop / sampleRate, sampleRate, voiced: Uint8Array.from(smoothed, (v) => (v > 0 ? 1 : 0)) };
}

/** 鎶婃洸绾块噷鐭簬 maxGapFrames 鐨勬棤澹扮己鍙ｇ敤绾挎€ф彃鍊煎～骞筹紙閬垮厤鎺╄斀婕忔帀浜哄０锛夈€?*/
function fillGaps(f0, maxGapFrames = 8) {
  const out = Float32Array.from(f0);
  const n = f0.length;
  let i = 0;
  while (i < n) {
    if (f0[i] > 0) { i++; continue; }
    let j = i;
    while (j < n && f0[j] <= 0) j++;
    const gap = j - i;
    const left = i > 0 ? f0[i - 1] : 0;
    const right = j < n ? f0[j] : 0;
    if (gap <= maxGapFrames && left > 0 && right > 0) {
      for (let k = i; k < j; k++) {
        const t = (k - i + 1) / (gap + 1);
        out[k] = left + (right - left) * t;
      }
    }
    i = j;
  }
  return out;
}

/** 缁熻涓€娈垫洸绾跨殑闊冲煙淇℃伅銆?*/
function f0Stats(f0, voiced) {
  const vals = [];
  for (let i = 0; i < f0.length; i++) if (f0[i] > 0 && (!voiced || voiced[i])) vals.push(f0[i]);
  if (!vals.length) return { count: 0, min: 0, max: 0, median: 0, mean: 0 };
  vals.sort((a, b) => a - b);
  const sum = vals.reduce((s, v) => s + v, 0);
  return {
    count: vals.length,
    min: vals[0],
    max: vals[vals.length - 1],
    median: vals[Math.floor(vals.length / 2)],
    mean: sum / vals.length,
  };
}


// ===========================================================================
// 浜哄０/浼村鍒嗙锛氫腑缃０閬?+ 璋愭尝鎺╄斀
// ===========================================================================

// 浜哄０/浼村鍒嗙锛堥樁娈?1锛氳皭娉㈡帺钄芥硶锛夈€?//
// 鎬濊矾锛氫汉澹板嚑涔庢€绘槸灞呬腑鐨勶紝鎵€浠ュ厛鐢ㄤ腑/渚у０閬撴妸灞呬腑鍐呭鍙栧嚭鏉ワ紙mid = (L+R)/2锛夛紝
// 鍐嶅湪 mid 鐨勯璋变笂锛屽彧淇濈暀銆屽師浜哄０鍩洪鍙婂叾璋愭尝銆嶉檮杩戠殑鑳介噺锛屽叾浣欒涓轰即濂忋€?// 杩欐牱寰楀埌鐨?vocalEst 鏄€屼汉澹颁及璁°€嶏紝浼村 = 鍘熷闊抽 鈭?vocalEst锛?// 浼村閲屽眳涓殑榧撱€佽礉鏂洜涓轰笉鍦ㄤ汉澹拌皭娉笂鑰岃淇濈暀銆?//
// 闃舵 2 棰勭暀锛氭妸 estimateVocalTrack / extractVocal 鎹㈡垚妯″瀷鎺ㄧ悊鍗冲彲锛屾帴鍙ｄ笉鍙樸€?

/** 鍦ㄤ腑缃０閬撲笂浼拌浜哄０闊抽珮銆? *  鏈変即濂忔椂鐢ㄣ€岃皭娉㈡樉钁楀害 + 鏄庝寒搴︺€嶉€変汉澹帮紙YIN 瀹规槗閿佸埌浼村鐨勫拰寮?浣庨煶锛夛紱
 *  骞插噣浜哄０锛堝垎绂诲悗锛夊啀鐢?YIN 绮句慨銆?*/
function estimateVocalTrack(mid, sampleRate, { frame = 2048, hop = 512 } = {}) {
  const track = salientPitchTrack(mid, sampleRate, { frame, hop, fmin: 90, fmax: 900 });
  track.f0 = medianFilter(track.f0, 5);
  return track;
}

/** 鍒嗙鍑轰汉澹板悗锛岀敤 YIN 鍦ㄥ共鍑€淇″彿涓婄簿淇煶楂橈紙鍙€夌浜岃疆锛夈€?*/
function refineVocalTrack(vocal, sampleRate, { frame = 2048, hop = 512 } = {}) {
  const track = pitchTrack(vocal, sampleRate, { frame, hop, band: [120, 3500], threshold: 0.15, minF0: 90, maxF0: 900 });
  track.f0 = medianFilter(track.f0, 5);
  return track;
}

/**
 * 璋愭尝鎺╄斀鎻愬彇浜哄０銆? * @returns {{ vocal: Float32Array, accompaniment: [Float32Array, Float32Array], maskEnergy: number }}
 */
function extractVocal(left, right, sampleRate, track, {
  frame = 2048, hop = 512, lowHz = 130, highHz = 6000, harmonicWidth = 0.35, softFloor = 0.04,
  unvoicedBandGain = 0.6,
} = {}) {
  const n = left.length;
  const mid = new Float32Array(n);
  for (let i = 0; i < n; i++) mid[i] = (left[i] + right[i]) * 0.5;

  const st = stft(mid, { frame, hop });
  const binHz = sampleRate / frame;
  const lowBin = Math.max(1, Math.floor(lowHz / binHz));
  const highBin = Math.min(frame / 2 - 1, Math.ceil(highHz / binHz));

  let maskEnergy = 0;
  for (let t = 0; t < st.frames.length; t++) {
    const { re, im } = st.frames[t];
    const f0 = track.f0[t] || 0;
    if (f0 <= 0) {
      // 闊抽珮娌¤窡鍒扮殑甯э細鐢ㄥ甫閫氬厹搴曪紝鎶婁汉澹伴娈电殑灞呬腑鍐呭鏁翠綋鍑忔帀涓€閮ㄥ垎锛?      // 淇濊瘉鍘熶汉澹颁笉娈嬬暀锛堜唬浠锋槸杩欎竴甯х殑灞呬腑浼村涔熶細琚墛寮憋級
      for (let b = 0; b < frame / 2; b++) {
        const m = b >= lowBin && b <= highBin ? unvoicedBandGain : 0;
        re[b] *= m; im[b] *= m;
        const mirror = frame - b;
        if (mirror < frame && b > 0) { re[mirror] = re[b]; im[mirror] = -im[b]; }
      }
      continue;
    }
    const mask = new Float32Array(frame / 2);
    mask.fill(softFloor);
    const widthHz = Math.max(f0 * harmonicWidth, binHz * 1.2);
    for (let h = 1; h * f0 < highHz; h++) {
      const center = (h * f0) / binHz;
      const halfW = widthHz / binHz;
      const from = Math.max(lowBin, Math.floor(center - halfW * 2));
      const to = Math.min(highBin, Math.ceil(center + halfW * 2));
      for (let b = from; b <= to; b++) {
        const d = Math.abs(b - center) / halfW;
        const w = d <= 1 ? 1 : Math.max(0, 1 - (d - 1));
        if (w > mask[b]) mask[b] = w;
      }
    }
    for (let b = 0; b < frame / 2; b++) {
      const m = b >= lowBin && b <= highBin ? mask[b] : 0;
      re[b] *= m; im[b] *= m;
      // 鍏辫江瀵圭О锛屼繚璇侀€嗗彉鎹㈠緱鍒板疄淇″彿
      const mirror = frame - b;
      if (mirror < frame && b > 0) { re[mirror] = re[b]; im[mirror] = -im[b]; }
      if (m > 0.5) maskEnergy += re[b] * re[b] + im[b] * im[b];
    }
  }

  const vocal = istft(st, { frame, hop, window: st.window });
  const vLen = Math.min(n, vocal.length);
  const outL = new Float32Array(n);
  const outR = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const v = i < vLen ? vocal[i] : 0;
    outL[i] = left[i] - v;
    outR[i] = right[i] - v;
  }
  return { vocal: vocal.slice(0, n), accompaniment: [outL, outR], maskEnergy };
}


// ===========================================================================
// 閲嶅畾闊抽珮锛歍D-PSOLA銆乄SOLA
// ===========================================================================

// TD-PSOLA锛氭妸涓€娈佃闊虫寜鐩爣闊抽珮鏇茬嚎閲嶆柊銆屽敱銆嶅嚭鏉ワ紝鍚屾椂淇濈暀闊宠壊锛堝叡鎸嘲锛変笌鍐呭锛堝瓧锛夈€?//
// 鍘熺悊锛?//  1. 鍦ㄥ師濮嬭闊充笂鎸夊熀闊冲懆鏈熸墦銆屽熀闊虫爣璁般€嶏紙pitch marks锛夈€?//  2. 鍚堟垚鏃讹紝鍦ㄨ緭鍑烘椂闂磋酱涓婃寜鐩爣鍛ㄦ湡鏀剧疆銆岄绮掋€嶏紝
//     姣忎釜棰楃矑鍙栬嚜婧愪俊鍙蜂腑鏌愪釜鍩洪煶鏍囪鍓嶅悗鍚勪竴涓簮鍛ㄦ湡锛岀敤姹夊畞绐楀姞鏉冨悗鍙犲姞銆?//  3. 棰楃矑鍙栬嚜鍘熷娉㈠舰 鈫?棰戣氨鍖呯粶锛堝叡鎸嘲锛変笉鍙橈紝鎵€浠ラ煶鑹插拰鍜瓧淇濇寔锛?//     棰楃矑鐨勯棿璺濇敼鎴愮洰鏍囧懆鏈?鈫?闊抽珮鍙樻垚鐩爣鏃嬪緥銆?//
// 鍚屾椂鏀寔鏃堕棿浼哥缉锛氳緭鍑烘椂闂?鈫?婧愭椂闂?鐨勬槧灏勭敱璋冪敤鏂圭粰鍑恒€?
/** 鏍规嵁闊抽珮鏇茬嚎鍦ㄤ俊鍙蜂笂鎵撳熀闊虫爣璁般€?*/
function pitchMarks(x, sampleRate, track) {
  const marks = [];
  const periodAt = (sample) => {
    const t = Math.floor(sample / track.hop);
    const f0 = track.f0[Math.min(Math.max(t, 0), track.f0.length - 1)] || 0;
    return f0 > 0 ? sampleRate / f0 : 0;
  };
  const isVoiced = (sample) => {
    const t = Math.floor(sample / track.hop);
    return (track.f0[Math.min(Math.max(t, 0), track.f0.length - 1)] || 0) > 0;
  };
  // 鎵惧眬閮ㄥ嘲鍊硷紙鐢ㄧ粷瀵瑰€硷級锛岀敤浜庢妸鏍囪鍚搁檮鍒版尝褰㈠嘲鍊间笂
  const snap = (pos, period) => {
    const range = Math.max(2, Math.floor(period / 3));
    let best = pos;
    let bestV = -1;
    for (let i = Math.max(1, pos - range); i <= Math.min(x.length - 2, pos + range); i++) {
      const v = Math.abs(x[i]);
      if (v > bestV) { bestV = v; best = i; }
    }
    return best;
  };

  let pos = 0;
  while (pos < x.length) {
    const period = periodAt(pos);
    if (period > 0 && isVoiced(pos)) {
      const snapped = snap(pos, period);
      marks.push({ pos: snapped, period, voiced: true });
      pos = snapped + Math.max(2, Math.round(period));
    } else {
      // 鏃犲０娈碉細鎸夊浐瀹氭闀挎帹杩涳紝鏍囪涓烘棤澹?      const step = Math.round(sampleRate * 0.005);
      marks.push({ pos, period: step, voiced: false });
      pos += step;
    }
  }
  return marks;
}

/**
 * PSOLA 閲嶅悎鎴愩€? * @param {Float32Array} x 婧愪俊鍙凤紙鐢ㄦ埛鐨勪竴娈佃闊筹級
 * @param {Array} marks 鍩洪煶鏍囪
 * @param {number} sampleRate
 * @param {object} opts
 *   - outF0(tSec) 鐩爣闊抽珮锛圚z锛夛紝0 琛ㄧず璇ュ鏃犲０
 *   - srcTime(tSec) 杈撳嚭鏃堕棿 鈫?婧愭椂闂?鐨勬槧灏勶紙绉掞級
 *   - outDurSec 杈撳嚭鏃堕暱
 *   - maxShiftSemitones 瓒呰繃杩欎釜璺ㄥ害鐨勫彉璋冭涓轰笉鍙敤锛堣繑鍥炶鍛婏級
 */
function psolaResynthesize(x, marks, sampleRate, { outF0, srcTime, outDurSec, maxShiftSemitones = 9 }) {
  const outLen = Math.round(outDurSec * sampleRate);
  const out = new Float32Array(outLen);
  const norm = new Float32Array(outLen);
  const warnings = [];

  // 鏍囪鎸変綅缃帓搴忥紝渚夸簬浜屽垎鏌ユ壘鏈€杩戞爣璁?  const sorted = marks.slice().sort((a, b) => a.pos - b.pos);
  const findMark = (srcSample) => {
    let lo = 0, hi = sorted.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (sorted[mid].pos < srcSample) lo = mid + 1; else hi = mid;
    }
    // 鍙?lo 涓?lo-1 涓洿杩戠殑
    const a = sorted[lo];
    const b = sorted[Math.max(0, lo - 1)];
    return Math.abs(a.pos - srcSample) <= Math.abs(b.pos - srcSample) ? a : b;
  };

  let outPos = 0;
  let guard = 0;
  while (outPos < outLen && guard++ < outLen * 4) {
    const tOut = outPos / sampleRate;
    const tSrc = srcTime(tOut);
    const srcSample = Math.max(0, Math.min(x.length - 1, Math.round(tSrc * sampleRate)));
    const targetF0 = outF0(tOut);
    const mark = findMark(srcSample);

    if (targetF0 > 0 && mark.voiced && mark.period > 1) {
      // 鍙樿皟璺ㄥ害妫€鏌?      const srcF0 = sampleRate / mark.period;
      const shift = Math.abs(12 * Math.log2(targetF0 / srcF0));
      if (shift > maxShiftSemitones && warnings.length < 8) {
        warnings.push(`t=${tOut.toFixed(2)}s 鍙樿皟 ${shift.toFixed(1)} 鍗婇煶锛?{srcF0.toFixed(0)}鈫?{targetF0.toFixed(0)}Hz锛塦);
      }
      const grainLen = Math.round(mark.period * 2);
      const half = grainLen >> 1;
      const center = mark.pos;
      for (let i = -half; i <= half; i++) {
        const s = center + i;
        const d = outPos + i;
        if (s < 0 || s >= x.length || d < 0 || d >= outLen) continue;
        const w = 0.5 - 0.5 * Math.cos((2 * Math.PI * (i + half)) / grainLen);
        out[d] += x[s] * w;
        norm[d] += w;
      }
      outPos += Math.max(1, Math.round(sampleRate / targetF0));
    } else {
      // 鏃犲０娈碉細鐭獥鐩存帴鎷疯礉锛堣緟闊炽€佹皵澹帮級
      const seg = Math.max(8, Math.round(sampleRate * 0.005));
      const half = seg >> 1;
      for (let i = -half; i <= half; i++) {
        const s = srcSample + i;
        const d = outPos + i;
        if (s < 0 || s >= x.length || d < 0 || d >= outLen) continue;
        const w = 0.5 - 0.5 * Math.cos((2 * Math.PI * (i + half)) / seg);
        out[d] += x[s] * w;
        norm[d] += w;
      }
      outPos += seg;
    }
  }

  for (let i = 0; i < outLen; i++) if (norm[i] > 1e-4) out[i] /= norm[i];
  return { signal: out, warnings };
}

/**
 * WSOLA 鏃堕棿浼哥缉锛堢敤浜庢妸鐢ㄦ埛璇煶鎷変几鍒扮洰鏍囨钀芥椂闀匡級銆? * 鍙仛鏃堕棿杞村彉鎹紝涓嶆敼闊抽珮锛汸SOLA 鍐呴儴宸茬粡甯︽椂闂存槧灏勶紝杩欓噷鎻愪緵鐙珛鐗堟湰澶囩敤銆? */
function wsolaStretch(x, sampleRate, factor, { frame = 1024, tolerance = 256 } = {}) {
  if (Math.abs(factor - 1) < 1e-3) return Float32Array.from(x);
  const outLen = Math.round(x.length / factor);
  const out = new Float32Array(outLen + frame);
  const norm = new Float32Array(outLen + frame);
  const hopOut = frame >> 1;
  const hopSrc = Math.round(hopOut * factor);
  let outPos = 0;
  let srcPos = 0;
  let prevEnd = 0;
  while (srcPos + frame < x.length && outPos + frame < out.length) {
    // 鍦ㄥ宸寖鍥村唴鎵句笌涓婁竴娈靛熬閮ㄦ渶鐩镐技鐨勪綅缃?    let best = srcPos;
    if (prevEnd > 0) {
      let bestScore = -Infinity;
      for (let d = -tolerance; d <= tolerance; d += 8) {
        const cand = srcPos + d;
        if (cand < 0 || cand + frame >= x.length) continue;
        let score = 0;
        for (let i = 0; i < hopOut; i += 4) score += x[cand + i] * x[prevEnd + i];
        if (score > bestScore) { bestScore = score; best = cand; }
      }
    }
    for (let i = 0; i < frame; i++) {
      const w = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (frame - 1));
      out[outPos + i] += x[best + i] * w;
      norm[outPos + i] += w;
    }
    prevEnd = best + hopOut;
    srcPos += hopSrc;
    outPos += hopOut;
  }
  const res = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) res[i] = norm[i] > 1e-4 ? out[i] / norm[i] : 0;
  return res;
}


// ===========================================================================
// 娈佃惤鍒囧垎涓庨煶鍩熷尮閰?// ===========================================================================

// 娈佃惤鍒囧垎涓庛€岃皝鍞卞摢涓€娈点€嶇殑鍖归厤銆?
/**
 * 鎶婇煶楂樻洸绾垮垏鎴愯嫢骞层€屾湁澹版銆嶃€? * 鐩搁偦鏈夊０甯т箣闂寸殑闂撮殧灏忎簬 maxGap 瑙嗕负鍚屼竴娈碉紱杩囩煭鐨勬涓㈠純锛岃繃闀跨殑娈垫寜 maxDur 鍒囧紑銆? */
function voicedSegments(track, { minDur = 0.4, maxDur = 4.0, maxGap = 0.18 } = {}) {
  const segs = [];
  const n = track.f0.length;
  let start = -1;
  let lastVoiced = -1;
  const flush = (endIdx) => {
    if (start < 0) return;
    const s = start * track.hopSec;
    const e = (endIdx + 1) * track.hopSec;
    const dur = e - s;
    if (dur >= minDur) {
      const vals = [];
      for (let i = start; i <= endIdx; i++) if (track.f0[i] > 0) vals.push(track.f0[i]);
      vals.sort((a, b) => a - b);
      if (vals.length) {
        segs.push({
          start: s, end: e, dur,
          f0Min: vals[0], f0Max: vals[vals.length - 1], f0Median: vals[Math.floor(vals.length / 2)],
        });
      }
    }
    start = -1;
  };
  for (let i = 0; i < n; i++) {
    const v = track.f0[i] > 0;
    if (v) {
      if (start < 0) start = i;
      lastVoiced = i;
    } else if (start >= 0 && (i - lastVoiced) * track.hopSec > maxGap) {
      flush(lastVoiced);
    }
  }
  flush(lastVoiced);

  // 杩囬暱鐨勬鍐嶅垏
  const out = [];
  for (const s of segs) {
    if (s.dur <= maxDur) { out.push(s); continue; }
    const parts = Math.ceil(s.dur / maxDur);
    const step = s.dur / parts;
    for (let k = 0; k < parts; k++) {
      const a = s.start + k * step;
      const b = a + step;
      const vals = [];
      for (let i = Math.floor(a / track.hopSec); i < Math.ceil(b / track.hopSec) && i < n; i++) {
        if (track.f0[i] > 0) vals.push(track.f0[i]);
      }
      vals.sort((x, y) => x - y);
      if (!vals.length) continue;
      out.push({ start: a, end: b, dur: step, f0Min: vals[0], f0Max: vals[vals.length - 1], f0Median: vals[Math.floor(vals.length / 2)] });
    }
  }
  return out;
}

/**
 * 鎶婃钀藉垎閰嶇粰鐢ㄦ埛銆? * 浠ｄ环 = |娈佃惤涓綅闊抽珮 鈭?鐢ㄦ埛涓綅闊抽珮|锛堝崐闊筹級 + 鍧囪　鎯╃綒锛堝凡鍒嗛厤娈垫暟 脳 1.5锛夈€? * 闊冲煙鎺ヨ繎浼樺厛锛屽悓鏃跺敖閲忚姣忎釜浜洪兘鑳藉敱鍒般€? */
function assignSegments(segments, users, { balanceWeight = 1.5 } = {}) {
  const assigned = users.map(() => 0);
  const result = [];
  segments.forEach((seg, idx) => {
    const segMidi = hzToMidi(seg.f0Median);
    let best = -1;
    let bestCost = Infinity;
    users.forEach((u, ui) => {
      const cost = Math.abs(segMidi - hzToMidi(u.median)) + assigned[ui] * balanceWeight;
      if (cost < bestCost) { bestCost = cost; best = ui; }
    });
    if (best < 0) return;
    assigned[best]++;
    const u = users[best];
    const diff = Math.abs(segMidi - hzToMidi(u.median));
    result.push({
      index: idx,
      segment: seg,
      user: u,
      semitoneDiff: diff,
      reason: diff <= 3 ? '闊冲煙鎺ヨ繎' : (assigned[best] > 1 ? '鍧囪　鍒嗛厤' : '闊冲煙鏈€鎺ヨ繎'),
    });
  });
  return result;
}


// ===========================================================================
// 瀹為獙鍙颁富浣?// ===========================================================================

fs.mkdirSync(OUT_DIR, { recursive: true });

// 姝屾洸鍚堟垚绠楁硶瀹為獙鍙?// 鐢ㄦ硶锛歯ode src/lab.mjs
// 娴佺▼锛氬悎鎴愭祴璇曟瓕鏇诧紙鐪熷€煎凡鐭ワ級鈫?鍒嗙浼村/浜哄０ 鈫?鎻愬彇鍘熶汉澹版棆寰?//      鈫?涓や綅鐢ㄦ埛褰曢煶 鈫?鎸夐煶鍩熷垎閰嶆钀?鈫?PSOLA 閲嶅畾闊抽珮 鈫?浼村涓嶅彉銆佹浛鎹汉澹?鈫?瀵煎嚭 WAV + 鎸囨爣









// ---------------- 宸ュ叿 ----------------
const readWav = (file) => decodeWav(new Uint8Array(fs.readFileSync(file)));
function writeWav(file, channels, sampleRate) {
  fs.writeFileSync(file, encodeWav(channels, sampleRate));
  console.log(`  鍐欏嚭 ${path.basename(file)} (${(fs.statSync(file).size / 1024).toFixed(0)} KB)`);
}
const db = (v) => (v > 0 ? 20 * Math.log10(v) : -Infinity);
function corr(a, b) {
  let sa = 0, sb = 0, sab = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) { sa += a[i] * a[i]; sb += b[i] * b[i]; sab += a[i] * b[i]; }
  return sab / Math.sqrt(Math.max(1e-12, sa * sb));
}
/** 闀挎椂骞冲潎棰戣氨锛坉B锛夛紝鐢ㄤ簬姣旇緝闊宠壊鏄惁淇濇寔銆?*/
function ltas(x, sampleRate, { frame = 1024, hop = 512, lowHz = 200, highHz = 4000 } = {}) {
  const acc = new Float64Array(frame / 2);
  let count = 0;
  const re = new Float32Array(frame);
  for (let off = 0; off + frame <= x.length; off += hop) {
    for (let i = 0; i < frame; i++) re[i] = x[off + i] * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (frame - 1)));
    for (let k = 0; k < frame / 2; k++) {
      let sr = 0, si = 0;
      for (let i = 0; i < frame; i += 2) {
        const ang = (-2 * Math.PI * k * i) / frame;
        sr += re[i] * Math.cos(ang);
        si += re[i] * Math.sin(ang);
      }
      acc[k] += Math.sqrt(sr * sr + si * si);
    }
    count++;
  }
  const binHz = sampleRate / frame;
  const out = [];
  for (let k = Math.floor(lowHz / binHz); k <= Math.ceil(highHz / binHz) && k < frame / 2; k++) {
    out.push(20 * Math.log10(acc[k] / Math.max(1, count) + 1e-9));
  }
  return out;
}
function specCorr(a, b) {
  const n = Math.min(a.length, b.length);
  const ma = a.reduce((s, v) => s + v, 0) / n;
  const mb = b.reduce((s, v) => s + v, 0) / n;
  let sab = 0, sa = 0, sb = 0;
  for (let i = 0; i < n; i++) {
    sab += (a[i] - ma) * (b[i] - mb);
    sa += (a[i] - ma) ** 2;
    sb += (b[i] - mb) ** 2;
  }
  return sab / Math.sqrt(Math.max(1e-12, sa * sb));
}

// ---------------- 鍚堟垚娴嬭瘯姝屾洸锛堝甫宸茬煡鐪熷€硷級 ----------------
function resonator(x, sampleRate, freq, bw) {
  const r = Math.exp((-Math.PI * bw) / sampleRate);
  const theta = (2 * Math.PI * freq) / sampleRate;
  const a1 = 2 * r * Math.cos(theta);
  const a2 = -r * r;
  const y = new Float32Array(x.length);
  let y1 = 0, y2 = 0;
  for (let i = 0; i < x.length; i++) {
    const v = x[i] + a1 * y1 + a2 * y2;
    y2 = y1; y1 = v; y[i] = v;
  }
  return y;
}

function generateTestSong(durSec = 12) {
  const n = Math.round(durSec * SR);
  const L = new Float32Array(n);
  const R = new Float32Array(n);
  const trueVocal = new Float32Array(n);
  const melody = [220.0, 261.63, 293.66, 329.63, 392.0, 329.63, 293.66, 220.0];
  const noteDur = durSec / melody.length;
  const groundTruthF0 = new Float32Array(n);

  // 浜哄０锛氳剦鍐蹭覆 + 鍏辨尟宄帮紙灞呬腑锛?  const pulse = new Float32Array(n);
  let phase = 0;
  for (let i = 0; i < n; i++) {
    const t = i / SR;
    const idx = Math.min(melody.length - 1, Math.floor(t / noteDur));
    const f0 = melody[idx] * (1 + 0.012 * Math.sin(2 * Math.PI * 5.5 * t));
    groundTruthF0[i] = f0;
    phase += f0 / SR;
    if (phase >= 1) { phase -= 1; pulse[i] = 1; }
  }
  const f1 = resonator(pulse, SR, 800, 90);
  const f2 = resonator(pulse, SR, 1200, 110);
  const f3 = resonator(pulse, SR, 2600, 160);
  for (let i = 0; i < n; i++) {
    const t = i / SR;
    const local = (t % noteDur) / noteDur;
    const env = Math.min(1, local / 0.04) * Math.min(1, (1 - local) / 0.08);
    const v = (f1[i] * 1.0 + f2[i] * 0.6 + f3[i] * 0.3) * env * 0.42;
    trueVocal[i] = v;
    L[i] += v;
    R[i] += v;
  }

  // 浼村锛氬拰寮﹂摵搴曪紙宸﹀彸鍒嗗竷锛? 璐濇柉锛堝眳涓綆棰戯級+ 榧?  const chords = [
    [110.0, 130.81, 164.81],
    [87.31, 110.0, 130.81],
    [130.81, 164.81, 196.0],
    [98.0, 123.47, 146.83],
  ];
  const chordDur = durSec / chords.length;
  const pans = [[0.85, 0.15], [0.15, 0.85], [0.7, 0.3]];
  for (let c = 0; c < chords.length; c++) {
    const from = Math.round(c * chordDur * SR);
    const to = Math.round((c + 1) * chordDur * SR);
    chords[c].forEach((freq, k) => {
      const [pl, pr] = pans[k % pans.length];
      for (let i = from; i < to && i < n; i++) {
        const t = (i - from) / SR;
        const env = Math.min(1, t / 0.15) * Math.min(1, (chordDur - t) / 0.2);
        const s = (Math.sin(2 * Math.PI * freq * t) + 0.3 * Math.sin(2 * Math.PI * freq * 2 * t)) * env * 0.30;
        L[i] += s * pl;
        R[i] += s * pr;
      }
    });
    const bassF = chords[c][0] / 2;
    for (let i = from; i < to && i < n; i++) {
      const t = (i - from) / SR;
      const beat = (t % 0.75) / 0.75;
      const env = Math.min(1, beat / 0.05) * Math.min(1, (1 - beat) / 0.3);
      const s = Math.sin(2 * Math.PI * bassF * t) * env * 0.32;
      L[i] += s;
      R[i] += s;
    }
  }
  let seed = 12345;
  const rand = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff - 0.5; };
  for (let beat = 0; beat * 0.75 < durSec; beat++) {
    const start = Math.round(beat * 0.75 * SR);
    for (let i = 0; i < 0.12 * SR && start + i < n; i++) {
      const t = i / SR;
      const kick = Math.sin(2 * Math.PI * (60 + 60 * Math.exp(-t * 40)) * t) * Math.exp(-t * 18) * 0.38;
      L[start + i] += kick;
      R[start + i] += kick;
    }
    const hatStart = start + Math.round(0.375 * SR);
    for (let i = 0; i < 0.05 * SR && hatStart + i < n; i++) {
      const t = i / SR;
      const hat = rand() * Math.exp(-t * 60) * 0.26;
      L[hatStart + i] += hat * 0.3;
      R[hatStart + i] += hat * 1.0;
    }
  }

  // 褰掍竴鍖栵細浜哄０涓庝即濂忓垎鍒媺鍒扮洰鏍?RMS锛屽啀娣峰悎锛堟ā鎷熺湡瀹炴贩闊虫瘮渚嬶級
  const targetVocal = Math.pow(10, -18 / 20);
  const targetAcc = Math.pow(10, -20 / 20);
  const vocalRms = rms(trueVocal);
  const gv = vocalRms > 0 ? targetVocal / vocalRms : 1;
  for (let i = 0; i < n; i++) trueVocal[i] *= gv;
  const accL = new Float32Array(n);
  const accR = new Float32Array(n);
  for (let i = 0; i < n; i++) { accL[i] = L[i] - trueVocal[i] / gv; accR[i] = R[i] - trueVocal[i] / gv; }
  const accRms = Math.max(rms(accL), rms(accR));
  const ga = accRms > 0 ? targetAcc / accRms : 1;
  for (let i = 0; i < n; i++) {
    L[i] = accL[i] * ga + trueVocal[i];
    R[i] = accR[i] * ga + trueVocal[i];
  }
  const p = Math.max(peak(L), peak(R));
  const g = p > 0.95 ? 0.95 / p : 1;
  for (let i = 0; i < n; i++) { L[i] *= g; R[i] *= g; trueVocal[i] *= g; }

  return { left: L, right: R, trueVocal, groundTruthF0, melody, noteDur };
}

// ---------------- 璺戝叏娴佺▼ ----------------
console.log('=== 1. 璇诲叆鐪熷疄璇煶鏍锋湰锛堜袱浣嶇敤鎴风殑褰曢煶锛?===');
function loadUser(file, id, name) {
  const wav = readWav(path.join(SAMPLES_DIR, file));
  const mono = resample(wav.channels[0], wav.sampleRate, SR);
  const track = pitchTrack(mono, SR, { frame: 1024, hop: 256, band: [70, 3500] });
  track.f0 = medianFilter(track.f0, 5);
  const stats = f0Stats(track.f0, track.voiced);
  const marks = pitchMarks(mono, SR, track);
  return { id, name, x: mono, track, marks, median: stats.median, min: stats.min, max: stats.max };
}
const users = [
  loadUser('sample-a-zh.wav', 'u1', '鐢ㄦ埛A锛堜腑鏂囧コ澹帮級'),
  loadUser('sample-b-en.wav', 'u2', '鐢ㄦ埛B锛堣嫳鏂囧コ澹帮級'),
];
for (const u of users) {
  console.log(`  ${u.name}锛氭椂闀?${(u.x.length / SR).toFixed(2)}s锛屼腑浣嶉煶楂?${u.median.toFixed(1)}Hz锛?{hzToMidi(u.median).toFixed(1)} MIDI锛夛紝鑼冨洿 ${u.min.toFixed(0)}~${u.max.toFixed(0)}Hz`);
}

console.log('\n=== 2. 鐢熸垚鍚堟垚娴嬭瘯姝屾洸锛堝惈宸茬煡鐪熷€硷級 ===');
const song = generateTestSong(12);
console.log(`  鏃堕暱 ${(song.left.length / SR).toFixed(2)}s锛屾棆寰?${song.melody.length} 涓煶锛屾瘡闊?${song.noteDur.toFixed(2)}s`);
writeWav(path.join(OUT_DIR, '杈撳叆-娴嬭瘯姝屾洸.wav'), [song.left, song.right], SR);

console.log('\n=== 3. 浜哄０/浼村鍒嗙锛堜袱杞細鏄捐憲搴︾矖浼?鈫?骞插噣浜哄０绮句慨锛?===');
const mid = new Float32Array(song.left.length);
for (let i = 0; i < mid.length; i++) mid[i] = (song.left[i] + song.right[i]) * 0.5;
const coarseTrack = estimateVocalTrack(mid, SR);
const sep1 = extractVocal(song.left, song.right, SR, coarseTrack);
const refined = refineVocalTrack(sep1.vocal, SR);
const vocalTrack = { ...refined, f0: fillGaps(refined.f0, 10) };
const sep = extractVocal(song.left, song.right, SR, vocalTrack);
writeWav(path.join(OUT_DIR, '鍒嗙-浜哄０浼拌.wav'), [sep.vocal], SR);
writeWav(path.join(OUT_DIR, '鍒嗙-浼村.wav'), sep.accompaniment, SR);

const vocalCorr = corr(sep.vocal, song.trueVocal);
const vocalErr = Float32Array.from(sep.vocal, (v, i) => v - song.trueVocal[i]);
const vocalSNR = db(rms(song.trueVocal)) - db(rms(vocalErr));
const trueAccL = Float32Array.from(song.left, (v, i) => v - song.trueVocal[i]);
const accErr = Float32Array.from(sep.accompaniment[0], (v, i) => v - trueAccL[i]);
const vocalLevel = db(rms(song.trueVocal));
const accLevel = db(rms(trueAccL));
const accSNR = accLevel - db(rms(accErr));
console.log(`  娣烽煶鐢靛钩锛氫汉澹?${vocalLevel.toFixed(1)} dB锛屼即濂?${accLevel.toFixed(1)} dB`);
console.log(`  浜哄０浼拌涓庣湡鍊肩浉鍏崇郴鏁?${vocalCorr.toFixed(3)}锛屼汉澹?SNR ${vocalSNR.toFixed(1)} dB`);
console.log(`  浼村淇濈湡搴?SNR ${accSNR.toFixed(1)} dB锛堜即濂忛噷娈嬬暀鐨勪汉澹拌宸紝鐩稿浼村鐢靛钩锛塦);

console.log('\n=== 4. 鍘熶汉澹伴煶楂樻彁鍙?vs 鐪熷€?===');
let errSum = 0, errCnt = 0;
const cents = [];
for (let t = 0; t < vocalTrack.f0.length; t++) {
  const f0 = vocalTrack.f0[t];
  if (f0 <= 0) continue;
  const truth = song.groundTruthF0[Math.min(song.groundTruthF0.length - 1, Math.round(t * vocalTrack.hop + vocalTrack.frame / 2))];
  const c = 1200 * Math.log2(f0 / truth);
  cents.push(c);
  errSum += Math.abs(c); errCnt++;
}
cents.sort((a, b) => a - b);
console.log(`  鏈夊０甯?${errCnt}/${vocalTrack.f0.length}锛屽钩鍧囩粷瀵硅宸?${(errSum / Math.max(1, errCnt)).toFixed(1)} 闊冲垎锛屼腑浣嶈宸?${cents[Math.floor(cents.length / 2)]?.toFixed(1)} 闊冲垎`);

console.log('\n=== 5. 娈佃惤鍒囧垎涓庡垎閰?===');
const segments = voicedSegments(vocalTrack, { minDur: 0.4, maxDur: 3.0, maxGap: 0.2 });
console.log(`  鍒囧嚭 ${segments.length} 娈碉細${segments.map((s) => `${s.start.toFixed(2)}-${s.end.toFixed(2)}s(${s.f0Median.toFixed(0)}Hz)`).join('  ')}`);
const assignments = assignSegments(segments, users);
for (const a of assignments) {
  console.log(`  娈?${a.index}锛?{a.segment.start.toFixed(2)}-${a.segment.end.toFixed(2)}s锛屼腑浣?${a.segment.f0Median.toFixed(0)}Hz锛夆啋 ${a.user.name}锛堝樊 ${a.semitoneDiff.toFixed(1)} 鍗婇煶锛?{a.reason}锛塦);
}

console.log('\n=== 6. 閲嶅畾闊抽珮鍚堟垚锛圥SOLA锛?===');
const newVocal = new Float32Array(song.left.length);
const warnings = [];
const usedSlices = [];
const cursor = new Map(users.map((u) => [u.id, 0]));
assignments.forEach((a) => {
  const seg = a.segment;
  const D = seg.dur;
  const u = a.user;
  const U = u.x.length / SR;
  const sliceDur = Math.min(D, U);
  const maxStart = Math.max(0, U - sliceDur);
  const srcStart = Math.min(maxStart, cursor.get(u.id));
  cursor.set(u.id, srcStart + sliceDur);
  const stretch = sliceDur / D;
  const { signal, warnings: w } = psolaResynthesize(u.x, u.marks, SR, {
    outDurSec: D,
    outF0: (tOut) => {
      const f = f0At(vocalTrack, seg.start + tOut);
      return f > 0 ? f : 0;
    },
    srcTime: (tOut) => srcStart + tOut * stretch,
  });
  warnings.push(...w.map((s) => `[${u.name}] ${s}`));
  usedSlices.push({ segment: a.index, user: u.name, srcStart, srcEnd: srcStart + sliceDur, stretch });
  const off = Math.round(seg.start * SR);
  for (let i = 0; i < signal.length && off + i < newVocal.length; i++) newVocal[off + i] += signal[i];
});
console.log(`  鍚堟垚 ${assignments.length} 娈碉細${usedSlices.map((s) => `娈?{s.segment}鈫?{s.user}(${s.srcStart.toFixed(2)}-${s.srcEnd.toFixed(2)}s)`).join('  ')}`);
if (warnings.length) console.log(`  鍙樿皟璺ㄥ害璀﹀憡锛堝叡 ${warnings.length} 鏉★級锛?{warnings.slice(0, 3).join('锛?)}`);
writeWav(path.join(OUT_DIR, '杈撳嚭-鏂颁汉澹?wav'), [newVocal], SR);

console.log('\n=== 7. 閲嶅畾闊抽珮鍑嗙‘搴?===');
const outTrack = pitchTrack(newVocal, SR, { frame: 1024, hop: 256, band: [70, 3500] });
outTrack.f0 = medianFilter(outTrack.f0, 5);
const outErr = [];
for (let t = 0; t < outTrack.f0.length; t++) {
  const f = outTrack.f0[t];
  if (f <= 0) continue;
  const time = t * outTrack.hopSec + outTrack.frame / (2 * SR);
  const target = f0At(vocalTrack, time);
  if (target <= 0) continue;
  outErr.push(1200 * Math.log2(f / target));
}
outErr.sort((a, b) => a - b);
const outMedian = outErr[Math.floor(outErr.length / 2)] ?? 0;
const outWithin = outErr.filter((c) => Math.abs(c) <= 50).length / Math.max(1, outErr.length);
console.log(`  杈撳嚭闊抽珮 vs 鐩爣鏃嬪緥锛氭湁澹板抚 ${outErr.length}锛屼腑浣嶈宸?${outMedian.toFixed(1)} 闊冲垎锛岃宸?鈮?0 闊冲垎鍗犳瘮 ${(outWithin * 100).toFixed(0)}%`);

console.log('\n=== 8. 闊宠壊淇濇寔搴?===');
const refParts = [];
assignments.forEach((a) => {
  const s = usedSlices.find((x) => x.segment === a.index);
  const from = Math.round(s.srcStart * SR);
  const to = Math.round(s.srcEnd * SR);
  for (let i = from; i < to && i < a.user.x.length; i++) refParts.push(a.user.x[i]);
});
const refSignal = Float32Array.from(refParts);
const timbreCorr = specCorr(ltas(refSignal, SR), ltas(newVocal, SR));
console.log(`  杈撳嚭浜哄０ vs 鐢ㄦ埛璇煶锛堝疄闄呯敤鍒扮殑鍒囩墖锛夌殑闀挎椂骞冲潎棰戣氨鐩稿叧 ${timbreCorr.toFixed(3)}锛堣秺鎺ヨ繎 1 璇存槑闊宠壊瓒婂儚鐢ㄦ埛锛塦);

console.log('\n=== 9. 娣烽煶杈撳嚭 ===');
const vocalGain = 1.0;
const outL = new Float32Array(song.left.length);
const outR = new Float32Array(song.right.length);
for (let i = 0; i < outL.length; i++) {
  outL[i] = sep.accompaniment[0][i] + newVocal[i] * vocalGain;
  outR[i] = sep.accompaniment[1][i] + newVocal[i] * vocalGain;
}
const mixPeak = Math.max(peak(outL), peak(outR));
const mixGain = mixPeak > 0 ? 0.9 / mixPeak : 1;
for (let i = 0; i < outL.length; i++) { outL[i] *= mixGain; outR[i] *= mixGain; }
const limitedL = softLimit(outL);
const limitedR = softLimit(outR);
writeWav(path.join(OUT_DIR, '杈撳嚭-鏇挎崲鍚庢瓕鏇?wav'), [limitedL, limitedR], SR);
console.log(`  杈撳嚭宄板€?${peak(limitedL).toFixed(3)}锛堟湭鍓婃尝锛夛紝鏃堕暱 ${(outL.length / SR).toFixed(2)}s`);

console.log('\n=== 姹囨€?===');
const report = {
  users: users.map((u) => ({ name: u.name, medianHz: +u.median.toFixed(1), midi: +hzToMidi(u.median).toFixed(1), rangeHz: [Math.round(u.min), Math.round(u.max)] })),
  separation: {
    vocalCorr: +vocalCorr.toFixed(3),
    vocalSNR_dB: +vocalSNR.toFixed(1),
    accompanimentSNR_dB: +accSNR.toFixed(1),
    mixLevel_dB: { vocal: +vocalLevel.toFixed(1), accompaniment: +accLevel.toFixed(1) },
  },
  pitchTracking: { voicedFrames: errCnt, meanAbsCents: +(errSum / Math.max(1, errCnt)).toFixed(1), medianCents: +(cents[Math.floor(cents.length / 2)] ?? 0).toFixed(1) },
  segments: segments.map((s) => ({ start: +s.start.toFixed(2), end: +s.end.toFixed(2), medianHz: Math.round(s.f0Median) })),
  assignment: assignments.map((a) => ({ segment: a.index, user: a.user.name, semitoneDiff: +a.semitoneDiff.toFixed(1), reason: a.reason })),
  repitch: { frames: outErr.length, medianCents: +outMedian.toFixed(1), within50Cents: +(outWithin * 100).toFixed(0) },
  timbre: { ltasCorr: +timbreCorr.toFixed(3) },
  output: { peak: +peak(limitedL).toFixed(3), durationSec: +(outL.length / SR).toFixed(2) },
};
console.log(JSON.stringify(report, null, 2));
fs.writeFileSync(path.join(OUT_DIR, '绠楁硶楠岃瘉鎶ュ憡.json'), JSON.stringify(report, null, 2), 'utf8');
