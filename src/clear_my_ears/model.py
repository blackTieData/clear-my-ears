"""Fetch DeepFilterNet3 and rewrite its ONNX graphs so they run one frame at a time.

The published graphs take a whole sequence: they zero-pad the time axis in front of
each temporal convolution and start every GRU from a zero state. For live audio we
need the opposite: one new frame per call, with the history supplied by the caller.
`convert` removes the time padding (the caller passes the last k frames instead) and
turns every GRU's hidden state into an explicit input and output.
"""

from __future__ import annotations

import hashlib
import io
import os
import tarfile
import urllib.request
from pathlib import Path

import onnx
from onnx import TensorProto, helper

MODEL_URL = (
    "https://raw.githubusercontent.com/Rikorose/DeepFilterNet/v0.5.6/"
    "models/DeepFilterNet3_onnx.tar.gz"
)
MODEL_SHA256 = "c94d91f70911001c946e0fabb4aa9adc37045f45a03b56008cb0c8244cb63616"
PARTS = ("enc", "erb_dec", "df_dec")


def default_model_dir() -> Path:
    root = os.environ.get("CLEAR_MY_EARS_HOME") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "clear-my-ears"
    )
    return Path(root) / "dfn3-streaming"


def convert(model: onnx.ModelProto) -> onnx.ModelProto:
    """Return a copy of `model` that processes a single frame per call."""
    model = onnx.ModelProto.FromString(model.SerializeToString())
    g = model.graph

    # Temporal convolutions are preceded by a Pad that only pads the time axis.
    # Skip it: the caller supplies the previous frames, so the convolution's
    # "valid" output is exactly one frame.
    skipped = {n.output[0]: n.input[0] for n in g.node if n.op_type == "Pad"}
    for n in g.node:
        for i, name in enumerate(n.input):
            if name in skipped:
                n.input[i] = skipped[name]

    # Carry GRU state across calls.
    k = 0
    for n in g.node:
        if n.op_type != "GRU":
            continue
        hidden = next(a.i for a in n.attribute if a.name == "hidden_size")
        while len(n.input) < 6:
            n.input.append("")
        while len(n.output) < 2:
            n.output.append("")
        n.input[5] = f"h{k}_in"
        n.output[1] = f"h{k}_out"
        g.input.append(helper.make_tensor_value_info(f"h{k}_in", TensorProto.FLOAT, [1, 1, hidden]))
        g.output.append(helper.make_tensor_value_info(f"h{k}_out", TensorProto.FLOAT, [1, 1, hidden]))
        k += 1

    # Drop nodes that no longer feed an output (the old padding and zero-state chains).
    needed = {o.name for o in g.output}
    keep = []
    for n in reversed(list(g.node)):
        if any(o in needed for o in n.output):
            keep.append(n)
            needed.update(i for i in n.input if i)
    del g.node[:]
    g.node.extend(reversed(keep))
    return model


def install(dest: Path | None = None, source: str | os.PathLike | None = None) -> Path:
    """Download (or read `source`), verify, convert and store the model. Returns its directory."""
    dest = Path(dest) if dest else default_model_dir()
    if source is None:
        with urllib.request.urlopen(MODEL_URL, timeout=120) as r:
            blob = r.read()
    else:
        blob = Path(source).read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    if digest != MODEL_SHA256:
        raise RuntimeError(f"model archive checksum mismatch: got {digest}")

    dest.mkdir(parents=True, exist_ok=True)
    found = set()
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        for member in tar:
            stem, _, ext = os.path.basename(member.name).rpartition(".")
            if not member.isfile() or ext != "onnx" or stem not in PARTS:
                continue
            original = onnx.load_model_from_string(tar.extractfile(member).read())
            onnx.save(convert(original), dest / f"{stem}.onnx")
            found.add(stem)
    if found != set(PARTS):
        raise RuntimeError(f"model archive is missing {sorted(set(PARTS) - found)}")
    return dest


def ensure(model_dir: Path | None = None) -> Path:
    """Return the model directory, installing the model on first use."""
    model_dir = Path(model_dir) if model_dir else default_model_dir()
    if all((model_dir / f"{p}.onnx").exists() for p in PARTS):
        return model_dir
    return install(model_dir)
