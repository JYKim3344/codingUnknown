#!/usr/bin/env python3
"""실제 방향 학습을 끊어 재개한 뒤 연속 학습과 비교한다. test 음원은 읽지 않는다."""

import copy
from pathlib import Path
import tempfile
from unittest.mock import patch

import torch

import improve_experiments as X
import training_checkpoint as C


def main():
    torch.set_num_threads(2)
    X.T.DEVICE = torch.device("cpu")
    # worker 내부 난수까지 복원했다는 잘못된 보장을 피한다. 이 검사는 worker=0이다.
    X.engine.LOADER_OPTS = {"batch_size": 4, "num_workers": 0, "pin_memory": False}
    frame = X.T.train.head(12).reset_index(drop=True)
    spec = X.EXPERIMENTS["direction_attn_1152ep"]
    options = dict(seed=314, epochs=4, log=lambda line: None, label="resume-smoke",
                   channels=spec["channels"], config_name=spec["config_name"],
                   arch=spec["arch"], freq_keep=spec["freq_keep"],
                   checkpoint_interval=1, **spec["aug"])
    with tempfile.TemporaryDirectory(prefix="direction_resume_") as temporary:
        path = Path(temporary) / "state.pt"
        reference = copy.deepcopy(X.train_direction(frame, **options).state_dict())
        original_save = C.save_checkpoint

        def stop_after_two(*args, **kwargs):
            original_save(*args, **kwargs)
            if args[5] == 2:
                raise InterruptedError("Simulated interruption after epoch 2")

        with patch.object(C, "save_checkpoint", stop_after_two):
            try:
                X.train_direction(frame, checkpoint_path=path, **options)
            except InterruptedError:
                pass
            else:
                raise AssertionError("Interruption did not occur")
        resumed = X.train_direction(frame, checkpoint_path=path, **options).state_dict()
        assert all(torch.equal(reference[key], resumed[key]) for key in reference)
        print("PASS: interrupted/resumed real training equals uninterrupted CPU training")
        finished = X.train_direction(frame, checkpoint_path=path, **options).state_dict()
        assert all(torch.equal(resumed[key], finished[key]) for key in resumed)
        print("PASS: finished checkpoint resumes without extra optimizer steps")
        try:
            X.train_direction(frame.iloc[::-1], checkpoint_path=path, **options)
        except ValueError as error:
            assert "contract mismatch" in str(error)
        else:
            raise AssertionError("Changed training IDs were accepted")
        print("PASS: changed training split/order rejected")
        assert not path.with_suffix(".pt.tmp").exists()
        print("PASS: checkpoint written atomically")


if __name__ == "__main__":
    main()
