"""Sound effects from a text prompt (weights: Stability AI Community License). Runs in the `stableaudio` env.

One script, two engines, picked by WORKER_ENGINE:
  * stable-audio-3-sfx - Stable Audio 3 Small-SFX, through Stability's stable-audio-3 library
  * stable-audio-open  - Stable Audio Open 1.0, through diffusers
options: duration (seconds), seed, negative_prompt, steps, cfg_scale
"""
from __future__ import annotations

import os

from common import WorkerEngine, serve


class Small3(WorkerEngine):
    name = "stable-audio-3-sfx"
    stereo = True

    def load(self) -> None:
        from stable_audio_3 import StableAudioModel

        self.model = StableAudioModel.from_pretrained("small-sfx", device="cuda")
        self.sr = int(self.model.model_config["sample_rate"])

    def synth(self, item: dict):
        o = item["options"]
        # The released checkpoint is distilled: 8 steps without guidance. A negative prompt only has an
        # effect with guidance, so asking for one turns guidance on.
        cfg = float(o.get("cfg_scale") or (3.0 if o.get("negative_prompt") else 1.0))
        wav = self.model.generate(prompt=item["text"], negative_prompt=o.get("negative_prompt"),
                                  duration=float(o["duration"]), seed=int(o["seed"]),
                                  steps=int(o.get("steps") or 8), cfg_scale=cfg)
        return wav[0].clamp(-1, 1), self.sr


class Open1(WorkerEngine):
    name = "stable-audio-open"
    stereo = True

    def load(self) -> None:
        import torch
        from diffusers import StableAudioPipeline
        from huggingface_hub import hf_hub_download

        # Load by folder: given the repo name, diffusers also downloads model.safetensors, an unused 4.9 GB copy.
        folder = os.path.dirname(hf_hub_download("stabilityai/stable-audio-open-1.0", "model_index.json",
                                                 local_files_only=True))
        self.pipe = StableAudioPipeline.from_pretrained(folder, torch_dtype=torch.float16)
        self.pipe.to("cuda")
        self.pipe.set_progress_bar_config(disable=True)

    def synth(self, item: dict):
        import torch

        o = item["options"]
        wav = self.pipe(item["text"], negative_prompt=o.get("negative_prompt") or "low quality, average quality",
                        audio_end_in_s=float(o["duration"]), num_inference_steps=int(o.get("steps") or 100),
                        guidance_scale=float(o.get("cfg_scale") or 7.0),
                        generator=torch.Generator("cuda").manual_seed(int(o["seed"]))).audios[0]
        return wav.float().clamp(-1, 1), self.pipe.vae.sampling_rate


if __name__ == "__main__":
    serve({c.name: c for c in (Small3, Open1)}[os.environ["WORKER_ENGINE"]]())
