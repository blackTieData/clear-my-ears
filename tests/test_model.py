import tarfile

import numpy as np
import onnxruntime as ort

from clear_my_ears import dfn, model


def test_streaming_graphs_match_the_original_whole_sequence_graphs(assets, noisy, tmp_path):
    with tarfile.open(assets["model.tar.gz"]) as tar:
        tar.extractall(tmp_path, filter="data")
    original = {
        p: ort.InferenceSession(str(next(tmp_path.rglob(f"{p}.onnx"))), providers=["CPUExecutionProvider"])
        for p in model.PARTS
    }

    frames = 200
    est = dfn.SpeechEstimator()
    feats = [est._features(est._analysis(noisy[i * 480 : (i + 1) * 480])) for i in range(frames)]
    feat_erb = np.stack([f[0] for f in feats])[None, None]
    feat_spec = np.stack([f[1] for f in feats], axis=1)[None]

    names = [o.name for o in original["enc"].get_outputs()]
    ref = dict(zip(names, original["enc"].run(None, {"feat_erb": feat_erb, "feat_spec": feat_spec})))
    ref_mask = original["erb_dec"].run(None, {k: ref[k] for k in ("emb", "e3", "e2", "e1", "e0")})[0]
    ref_coefs = original["df_dec"].run(None, {"emb": ref["emb"], "c0": ref["c0"]})[0]

    est = dfn.SpeechEstimator()
    for i in range(frames):
        est._feat_erb = np.roll(est._feat_erb, -1, axis=2)
        est._feat_erb[0, 0, -1] = feats[i][0]
        est._feat_spec = np.roll(est._feat_spec, -1, axis=2)
        est._feat_spec[0, :, -1] = feats[i][1]
        enc = est._run(est._enc, est._enc_out, {"feat_erb": est._feat_erb, "feat_spec": est._feat_spec})
        est._c0 = np.roll(est._c0, -1, axis=2)
        est._c0[:, :, -1] = enc["c0"][:, :, 0]
        mask = est._run(est._erb_dec, est._erb_out, {k: enc[k] for k in ("emb", "e3", "e2", "e1", "e0")})["m"]
        coefs = est._run(est._df_dec, est._df_out, {"emb": enc["emb"], "c0": est._c0})["coefs"]
        np.testing.assert_allclose(mask[0, 0, 0], ref_mask[0, 0, i], atol=1e-4)
        np.testing.assert_allclose(coefs[0, 0], ref_coefs[0, i], atol=1e-4)
        np.testing.assert_allclose(enc["lsnr"].reshape(-1)[0], ref["lsnr"][0, i, 0], atol=1e-2)


def test_install_rejects_a_tampered_archive(tmp_path):
    bad = tmp_path / "bad.tar.gz"
    bad.write_bytes(b"not the model")
    try:
        model.install(dest=tmp_path / "out", source=bad)
    except RuntimeError as e:
        assert "checksum" in str(e)
    else:
        raise AssertionError("tampered archive was accepted")
