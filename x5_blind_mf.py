"""Windows Media Foundation H.264 writer and software NV12 decoder for X5 E."""
from contextlib import contextmanager
import ctypes as c
from pathlib import Path
import uuid

from PIL import Image

P, U, I, Q, L = c.c_void_p, c.c_uint32, c.c_int32, c.c_uint64, c.c_int64
ref = c.byref
plat = c.WinDLL("mfplat")
rw = c.WinDLL("mfreadwrite")
ole = c.OleDLL("ole32")
kernel = c.WinDLL("kernel32")
call_cache = {}


def limit_process(cores=4):
    handle = P(-1)
    process, system = Q(), Q()
    if not kernel.GetProcessAffinityMask(handle, ref(process), ref(system)):
        raise OSError("Cannot inspect CPU affinity")
    mask = process.value
    while mask.bit_count() > cores:
        mask &= mask-1
    if not kernel.SetProcessAffinityMask(handle, Q(mask)):
        raise OSError("Cannot restrict CPU affinity")
    if not kernel.SetPriorityClass(handle, 0x4000):  # BELOW_NORMAL_PRIORITY_CLASS
        raise OSError("Cannot set CPU priority")
    return mask


def guid(value):
    return c.create_string_buffer(uuid.UUID(value).bytes_le)


def media(value):
    return guid(value+"-0000-0010-8000-00aa00389b71")


VIDEO, RGB32, H264, NV12 = map(media, ["73646976", "00000016", "34363248", "3231564e"])
MAJOR = guid("48eba18e-f8c9-4687-bf11-0a74c9f96a8f")
SUBTYPE = guid("f7e34c9a-42e8-4714-b74b-cb29d72c35e5")
SIZE = guid("1652c33d-d6b2-4012-b834-72030849a37d")
RATE = guid("c459a2e8-3d2c-4e44-b132-fee5156c7bb0")
ASPECT = guid("c6376a1e-8d0a-4027-be45-6d9a0ad39bb6")
INTERLACE = guid("e2724bb8-e676-4806-b4b2-a8d6efb44ccd")
BITRATE = guid("20332624-fb0d-4d9e-bd0d-cbf6786c102e")
VIDEO_STREAM = U(0xfffffffc)
FRAME_DURATION = 500000  # 100ns units for 20 fps


def check(hr, name):
    if hr < 0:
        raise OSError(f"{name} HRESULT 0x{hr & 0xffffffff:08x}")


def method(obj, slot, types, *args):
    table = c.cast(obj, c.POINTER(c.POINTER(P)))[0]
    address = table[slot]
    key = address, types
    if key not in call_cache:
        call_cache[key] = c.WINFUNCTYPE(I, P, *types)(address)
    value = call_cache[key](obj, *args)
    check(value, f"COM slot {slot}")


def release(obj):
    if obj:
        method(obj, 2, ())
        obj.value = None


@contextmanager
def session():
    ole.CoInitializeEx(None, 0)
    check(plat.MFStartup(0x20070, 0), "MFStartup")
    try:
        yield
    finally:
        check(plat.MFShutdown(), "MFShutdown")
        ole.CoUninitialize()


@contextmanager
def video_type(subtype, width=0, height=0):
    mt = P()
    check(plat.MFCreateMediaType(ref(mt)), "MFCreateMediaType")
    try:
        method(mt, 24, (P, P), MAJOR, VIDEO)
        method(mt, 24, (P, P), SUBTYPE, subtype)
        if width:
            method(mt, 22, (P, Q), SIZE, (width << 32) | height)
            method(mt, 22, (P, Q), RATE, (20 << 32) | 1)
            method(mt, 22, (P, Q), ASPECT, (1 << 32) | 1)
            method(mt, 21, (P, U), INTERLACE, 2)
            if subtype is H264:
                method(mt, 21, (P, U), BITRATE, 2_400_000)
        yield mt
    finally:
        release(mt)


def encode(path, frames, width, height):
    """Default Source Reader and Sink Writer disable hardware transforms."""
    if path.exists():
        raise FileExistsError(path)
    writer, stream = P(), U()
    check(rw.MFCreateSinkWriterFromURL(c.c_wchar_p(str(path.resolve())), None, None, ref(writer)),
          "MFCreateSinkWriterFromURL")
    try:
        with video_type(H264, width, height) as mt:
            method(writer, 3, (P, P), mt, ref(stream))
        with video_type(RGB32, width, height) as mt:
            method(writer, 4, (U, P, P), stream, mt, None)
        method(writer, 5, ())
        for i, image in enumerate(frames):
            if image.size != (width, height) or image.mode != 'RGB':
                raise ValueError("Frame format mismatch")
            # Native RGB32 is stored bottom-up.
            data = image.tobytes("raw", "BGRX", 0, -1)
            sample, buf, dst = P(), P(), P()
            try:
                check(plat.MFCreateMemoryBuffer(len(data), ref(buf)), "MFCreateMemoryBuffer")
                method(buf, 3, (P, P, P), ref(dst), None, None)
                c.memmove(dst, data, len(data))
                method(buf, 4, ())
                method(buf, 6, (U,), len(data))
                check(plat.MFCreateSample(ref(sample)), "MFCreateSample")
                method(sample, 42, (P,), buf)
                method(sample, 36, (L,), i * FRAME_DURATION)
                method(sample, 38, (L,), FRAME_DURATION)
                method(writer, 6, (U, P), stream, sample)
            finally:
                release(sample)
                release(buf)
        method(writer, 11, ())
    finally:
        release(writer)


def decode(path, width, height):
    """Read every video frame with the software decoder. Return the luma plane."""
    reader = P()
    check(rw.MFCreateSourceReaderFromURL(c.c_wchar_p(str(path.resolve())), None, ref(reader)),
          "MFCreateSourceReaderFromURL")
    try:
        with video_type(NV12) as mt:
            method(reader, 7, (U, P, P), VIDEO_STREAM, None, mt)
        current = P()
        method(reader, 6, (U, P), VIDEO_STREAM, ref(current))
        try:
            shape, rate = Q(), Q()
            method(current, 8, (P, P), SIZE, ref(shape))
            method(current, 8, (P, P), RATE, ref(rate))
            if shape.value != ((width << 32) | height):
                raise ValueError(f"Wrong shape: {shape.value >> 32} x {shape.value & 0xffffffff}")
            if (rate.value >> 32) != 20 * (rate.value & 0xffffffff):
                raise ValueError(f"Expected 20 fps, got ratio {rate.value >> 32}/{rate.value & 0xffffffff}")
        finally:
            release(current)
        count = 0
        while True:
            flags, time, sample, buf, data, length = U(), L(), P(), P(), P(), U()
            try:
                method(reader, 9, (U, U, P, P, P, P), VIDEO_STREAM, 0, None, ref(flags), ref(time), ref(sample))
                if flags.value & 1:
                    raise ValueError(f"Reader error: {flags.value}")
                if flags.value & 2 and not sample:
                    break
                if not sample or abs(time.value - count * FRAME_DURATION) > 100:
                    raise ValueError(f"Invalid sample {count}: {time.value}, {flags.value}")
                method(sample, 41, (P,), ref(buf))
                method(buf, 3, (P, P, P), ref(data), None, ref(length))
                try:
                    if length.value != width * height * 3 // 2:
                        raise ValueError(f"Unexpected NV12 length {length.value}")
                    raw = c.string_at(data, width * height)
                finally:
                    method(buf, 4, ())
                count += 1
                yield Image.frombytes("L", (width, height), raw)
            finally:
                release(buf)
                release(sample)
    finally:
        release(reader)

