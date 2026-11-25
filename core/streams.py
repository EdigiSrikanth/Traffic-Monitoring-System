"""Live stream URLs: validation, per-protocol FFmpeg options, probing, ingest command.

Lessons carried over from Live-Drone-Analytics/optimisation/app_v3_opt.py (and its
handle-any-livestream.md review), each verified there:

* Input options are PER PROTOCOL, never global. `-reconnect*` exists only for http(s); on an
  rtmp:// or rtsp:// input FFmpeg exits with "Option reconnect not found" (their F1).
  RTSP is forced to TCP (UDP-first breaks behind NAT / 4G: their F3).
* DJI feeds carry proprietary SEI NAL units (type 245), broken DTS and bogus frame rates
  (1000/1, 0/0). Packet copy passes all of that downstream ("missing picture in access
  unit", 1000 fps, black output). The ingest therefore NORMALISES by default: decode and
  re-encode at a fixed, sane frame rate with a keyframe at every segment boundary.
  `+igndts` is never used (it produced the 1000 fps).
* Every scheme is validated up front with a clear error (their F12): nothing is started for
  a URL that cannot work.

Security (risk review B7/B8): only network schemes are accepted, FFmpeg gets a protocol
whitelist per scheme (an HLS playlist cannot pull file:// or other protocols), loopback /
link-local / metadata hosts are refused unless ALLOW_LOOPBACK_STREAMS=1 or the network is
listed in ALLOWED_STREAM_NETS, and credentials are masked in everything shown or logged.
"""
from __future__ import annotations

import ipaddress
import json
import os
import re
import socket
import subprocess
from fractions import Fraction
from urllib.parse import urlsplit

SCHEMES = ("rtsp", "rtsps", "rtmp", "rtmps", "http", "https", "srt", "udp")

# FFmpeg protocols each input scheme may use (nested ones included: rtsp -> rtp/udp/tcp)
PROTOCOL_WHITELIST = {
    "rtsp": "rtsp,rtp,srtp,udp,tcp",
    "rtsps": "rtsps,rtsp,rtp,srtp,udp,tcp,tls",
    "rtmp": "rtmp,tcp",
    "rtmps": "rtmps,rtmp,tcp,tls",
    "http": "http,tcp,hls,crypto,httpproxy",
    "https": "https,http,tcp,tls,hls,crypto,httpproxy",
    "srt": "srt,udp",
    "udp": "udp",
}

# ports of our own services that a stream URL must never point at
_FORBIDDEN_PORTS = {5442, 6392, 8610, 19997, 19998}


class StreamURLError(ValueError):
    """A URL that cannot or must not be used as a stream source (message is user-facing)."""


def scheme_of(url: str) -> str:
    return url.split("://", 1)[0].lower() if "://" in url else ""


def protocol_label(url: str) -> str:
    """Human label for the dashboard: RTSP, RTMP, HTTP-FLV, HLS, SRT, UDP, ..."""
    s = scheme_of(url)
    path = urlsplit(url).path.lower()
    if s in ("http", "https"):
        if path.endswith(".m3u8"):
            return "HLS"
        if path.endswith(".flv"):
            return "HTTP-FLV" if s == "http" else "HTTPS-FLV"
        if path.endswith(".ts"):
            return "MPEG-TS/HTTP"
        return s.upper()
    return s.upper()


def mask_url(url: str) -> str:
    """Hide passwords and keys: rtsp://u:p@h/x -> rtsp://u:***@h/x, ?key=abc -> ?key=***."""
    if not url:
        return url
    url = re.sub(r"(://[^:/@\s]+):[^@/\s]*@", r"\1:***@", url)
    return re.sub(r"([?&](?:key|pass|password|passphrase|secret|token|streamid)=)[^&]*", r"\1***", url,
                  flags=re.I)


def is_masked(url: str) -> bool:
    return "***" in (url or "")


def _allowed_nets() -> list:
    nets = []
    for part in os.getenv("ALLOWED_STREAM_NETS", "").split(","):
        part = part.strip()
        if part:
            nets.append(ipaddress.ip_network(part, strict=False))
    return nets


def validate_url(url: str, resolve: bool = True) -> str:
    """Return the URL if it may be used as a stream source, else raise StreamURLError."""
    url = (url or "").strip()
    if not url:
        raise StreamURLError("enter a stream URL")
    if any(c in url for c in "\n\r\t "):
        raise StreamURLError("the URL contains spaces or line breaks")
    s = scheme_of(url)
    if s not in SCHEMES:
        raise StreamURLError(f"unsupported protocol '{s or url[:12]}'. Use one of: "
                             + ", ".join(x + "://" for x in SCHEMES))
    parts = urlsplit(url)
    host = parts.hostname
    if s != "udp" and not host:
        raise StreamURLError("the URL has no host")
    if host is None:                      # udp://@:5000 (listen): local by definition
        if os.getenv("ALLOW_LOOPBACK_STREAMS") != "1":
            raise StreamURLError("udp:// listen URLs need ALLOW_LOOPBACK_STREAMS=1")
        return url
    try:
        port = parts.port
    except ValueError:
        raise StreamURLError("the URL has an invalid port")
    if resolve:
        try:
            infos = socket.getaddrinfo(host, None)
        except socket.gaierror:
            raise StreamURLError(f"cannot resolve host '{host}'")
        addrs = {ipaddress.ip_address(i[4][0]) for i in infos}
        allowed = _allowed_nets()
        loop_ok = os.getenv("ALLOW_LOOPBACK_STREAMS") == "1"
        for a in addrs:
            if any(a in n for n in allowed):
                continue
            if a.is_loopback or a.is_unspecified:
                if not loop_ok:
                    raise StreamURLError("streams from this server itself (localhost) are not allowed")
                if port in _FORBIDDEN_PORTS:
                    raise StreamURLError("that port belongs to this system's own services")
            elif a.is_link_local or a.is_multicast and s != "udp" or a.is_reserved:
                raise StreamURLError(f"address {a} is not allowed as a stream source")
    return url


def input_args(url: str, transport: str = "tcp", timeout_s: float = 10.0) -> list[str]:
    """FFmpeg/ffprobe options to put BEFORE `-i url` (per protocol, see module doc)."""
    s = scheme_of(url)
    us = str(int(timeout_s * 1e6))
    args = ["-protocol_whitelist", PROTOCOL_WHITELIST.get(s, s)]
    if s in ("rtsp", "rtsps"):
        args += ["-rtsp_transport", transport, "-timeout", us]
    elif s in ("http", "https"):
        args += ["-rw_timeout", us, "-reconnect", "1", "-reconnect_streamed", "1",
                 "-reconnect_on_network_error", "1", "-reconnect_delay_max", "5"]
    elif s in ("rtmp", "rtmps"):
        args += ["-rw_timeout", us]        # 'timeout' would be a LISTEN timeout for rtmp
    elif s == "srt":
        args += ["-rw_timeout", us]
    elif s == "udp":
        args += ["-rw_timeout", us]
    return args


def _rate(v: str | None) -> float | None:
    try:
        f = float(Fraction(v)) if v and v != "0/0" else None
    except (ValueError, ZeroDivisionError):
        return None
    return f


def sane_fps(*cands: float | None) -> float | None:
    """First plausible frame rate. DJI streams report 1000/1 or 0/0 (see module doc)."""
    for c in cands:
        if c and 1.0 <= c <= 120.0:
            return round(c, 3)
    return None


def probe_stream(url: str, transport: str = "tcp", timeout_s: float = 12.0,
                 trusted: bool = False) -> dict:
    """ffprobe a live URL: codec, size, fps. Raises StreamURLError with a readable reason.
    `trusted`: a URL we generated ourselves (our MediaMTX on localhost), not user input."""
    if not trusted:
        validate_url(url)
    cmd = ["ffprobe", "-v", "error", *input_args(url, transport, timeout_s=min(timeout_s, 8.0)),
           "-analyzeduration", "5000000", "-probesize", "5000000",
           "-select_streams", "v:0", "-show_entries",
           "stream=codec_name,profile,width,height,avg_frame_rate,r_frame_rate,pix_fmt",
           "-of", "json", url]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s + 5)
    except subprocess.TimeoutExpired:
        raise StreamURLError(f"no answer from the stream within {timeout_s:.0f} s")
    if out.returncode != 0:
        err = (out.stderr or "").strip().splitlines()
        reason = err[-1] if err else f"ffprobe exit {out.returncode}"
        raise StreamURLError(f"cannot open the stream: {mask_url(reason)[:200]}")
    streams = json.loads(out.stdout or "{}").get("streams") or []
    if not streams:
        raise StreamURLError("the stream has no video track")
    st = streams[0]
    avg, r = _rate(st.get("avg_frame_rate")), _rate(st.get("r_frame_rate"))
    fps = sane_fps(avg, r)
    return {"codec": st.get("codec_name"), "profile": st.get("profile"),
            "width": st.get("width"), "height": st.get("height"),
            "fps": fps, "fps_reported": avg or r, "fps_bogus": fps is None,
            "pix_fmt": st.get("pix_fmt"), "protocol": protocol_label(url)}


_NVENC: bool | None = None


def nvenc_available() -> bool:
    """h264_nvenc present and actually opens (a listed encoder may still fail at runtime)."""
    global _NVENC
    if _NVENC is None:
        try:
            r = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=256x144:r=5",
                                "-t", "0.4", "-c:v", "h264_nvenc", "-f", "null", "-"],
                               capture_output=True, timeout=20)
            _NVENC = r.returncode == 0
        except Exception:
            _NVENC = False
    return _NVENC


def encoder_args(mode: str, fps: float, segment_s: float) -> list[str]:
    """Video encoding for the ingest. 'copy' keeps the packets (clean sources only);
    everything else decodes and re-encodes at a fixed `fps` with a keyframe at every
    segment boundary, which also strips DJI's proprietary SEI units."""
    if mode == "copy":
        return ["-c:v", "copy"]
    gop = max(1, int(round(fps * segment_s)))
    rate = ["-fps_mode", "cfr", "-r", f"{fps:g}"]
    if mode == "nvenc" or (mode in ("auto", "normalize") and nvenc_available()):
        return [*rate, "-c:v", "h264_nvenc", "-preset", "p4", "-tune", "ll", "-rc", "vbr",
                "-cq", "23", "-g", str(gop), "-bf", "0", "-forced-idr", "1",
                "-force_key_frames", f"expr:gte(t,n_forced*{segment_s:g})", "-pix_fmt", "yuv420p"]
    return [*rate, "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency", "-crf", "23",
            "-g", str(gop), "-keyint_min", str(gop), "-sc_threshold", "0", "-bf", "0",
            "-force_key_frames", f"expr:gte(t,n_forced*{segment_s:g})", "-pix_fmt", "yuv420p"]


def ingest_command(url: str, run_dir: str, *, transport: str = "tcp", mode: str = "auto",
                   fps: float = 25.0, segment_s: float = 2.0, ffmpeg: str = "ffmpeg") -> list[str]:
    """One ingest run: live URL -> run_dir/index.m3u8 + seg_NNNNNN.ts (EVENT playlist).

    temp_file: segments and the playlist are written to .tmp and renamed when complete, so a
    reader never sees a half-written segment (risk B3). program_date_time: wall clock of each
    segment. Audio is dropped (-an)."""
    return [
        ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "warning", "-stats_period", "5",
        "-fflags", "+discardcorrupt+genpts", "-err_detect", "ignore_err",
        "-analyzeduration", "5000000", "-probesize", "5000000",
        *input_args(url, transport), "-i", url,
        "-map", "0:v:0", "-an", "-sn", "-dn",
        *encoder_args(mode, fps, segment_s),
        "-max_muxing_queue_size", "1024",
        "-f", "hls", "-hls_time", f"{segment_s:g}", "-hls_list_size", "0",
        "-hls_playlist_type", "event",
        "-hls_flags", "temp_file+program_date_time+independent_segments",
        "-hls_segment_type", "mpegts",
        "-hls_segment_filename", os.path.join(run_dir, "seg_%06d.ts"),
        os.path.join(run_dir, "index.m3u8"),
    ]
