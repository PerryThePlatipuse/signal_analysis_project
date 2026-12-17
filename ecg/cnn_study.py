"""Train and score the CNN + AAM configurations used in the final study."""

from functools import partial

from ecg.neural import encode_signals
from ecg.study_encoder_search import BATCH_SIZE, load_inputs, train_variant
from ecg.study_session_quality import save_model


def fit_encoder(prepared, output, epochs, seed, device):
    records, waveforms, roles, noisy = load_inputs(prepared)
    metadata = {
        "protocol": "unseen",
        "participants": sorted({records[i]["participant"] for i in roles["train"]}),
        "training_record_ids": [records[i]["record_id"] for i in roles["train"]],
        "training_records": len(roles["train"]),
        "embedding_size": 64,
        "head": "aam",
        "augment": True,
        "cross_session": records[0]["dataset"] == "heartprint",
    }
    model, metadata, _ = train_variant(
        records, waveforms, roles["train"], metadata, "cnn", epochs, seed, device,
    )
    encode = partial(encode_signals, model, device=device, batch_size=BATCH_SIZE)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_model(output, model, records, encode(waveforms), metadata)
    return records, waveforms, roles, noisy, encode


def selected_metrics(results, selected, *, identification="top1"):
    rank = results[selected[identification]]
    verify = results[selected["frr"]]
    return {
        "top1": rank["test"]["top1"], "eer": rank["test"]["eer"],
        "far": verify["test"]["far"], "frr": verify["test"]["frr"],
        "noisy_top1": rank["noise"]["top1"],
    }
