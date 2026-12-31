# Copyright    2024    Xiaomi Corp.        (authors:  Wei Kang
#                                                     Han Zhu)
#
# See ../../../../LICENSE for clarification regarding multiple authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
from typing import List, Optional, Tuple

import torch

from zipvoice.models.zipvoice import ZipVoiceBase


class ZipVoiceSimple(ZipVoiceBase):
    """Prompt-free ZipVoice for one or more speakers from the training set."""

    use_speech_condition = False

    def __init__(self, *args, num_speakers: int = 1, **kwargs):
        super().__init__(*args, **kwargs)
        if num_speakers < 1:
            raise ValueError("num_speakers must be positive")
        self.speaker_embed = (
            torch.nn.Embedding(num_speakers, self.feat_dim)
            if num_speakers > 1
            else None
        )

    def forward_text_condition(
        self,
        tokens: List[List[int]],
        features_lens: torch.Tensor,
        num_frames: int,
        speaker_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Expand token embeddings uniformly over each utterance.

        Args:
            tokens: Non-empty token ID sequences.
            features_lens: Frame counts before padding, shape (B,).
            num_frames: Padded batch width T.
            speaker_ids: Speaker embedding indices (B,) for multi-speaker models.

        Returns:
            Frame-level embeddings (B, T, F) and a boolean padding mask (B, T).
        """
        if not tokens or not all(tokens):
            raise ValueError("Each utterance must have at least one token")
        embed, tokens_lens = self.forward_text_embed(tokens)
        if self.speaker_embed is not None:
            if speaker_ids is None or speaker_ids.shape != (len(tokens),):
                raise ValueError("Expected one speaker ID per utterance")
            # Guidance drops the combined text and speaker condition together.
            speaker = self.speaker_embed(speaker_ids.to(embed.device))
            embed = embed + speaker[:, None, :].to(embed.dtype)
        elif speaker_ids is not None:
            raise ValueError("Omit speaker_ids for a single-speaker model")

        frames = torch.arange(num_frames, device=embed.device)
        padding_mask = frames >= features_lens[:, None]
        # Distribute the remainder across tokens instead of padding the last frames.
        indices = frames * tokens_lens[:, None] // features_lens[:, None]
        indices = indices.masked_fill(padding_mask, 0)
        condition = embed.gather(1, indices.unsqueeze(-1).expand(-1, -1, self.feat_dim))
        return condition.masked_fill(padding_mask.unsqueeze(-1), 0), padding_mask

    def forward(
        self,
        tokens: List[List[int]],
        features: torch.Tensor,
        features_lens: torch.Tensor,
        noise: torch.Tensor,
        t: torch.Tensor,
        condition_drop_ratio: float = 0.0,
        speaker_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute the flow-matching loss over all non-padding frames.

        Args:
            tokens: Token IDs for each transcript.
            features: Target acoustic features (B, T, F).
            features_lens: Number of valid frames per utterance (B,).
            noise: Initial noise with the same shape as features.
            t: Interpolation times (B, 1, 1).
            condition_drop_ratio: Probability of dropping conditioning for guidance.
            speaker_ids: Speaker embedding indices (B,) for multi-speaker models.

        Returns:
            Mean squared velocity error.
        """
        condition, padding_mask = self.forward_text_condition(
            tokens, features_lens, features.size(1), speaker_ids
        )
        if condition_drop_ratio > 0:
            drop = torch.rand(len(tokens), 1, 1, device=features.device)
            condition = condition.masked_fill(drop < condition_drop_ratio, 0)

        velocity = self.forward_fm_decoder(
            t=t,
            xt=features * t + noise * (1 - t),
            text_condition=condition,
            padding_mask=padding_mask,
        )
        error = (velocity - (features - noise)).square().mean(dim=-1)
        return error.masked_fill(padding_mask, 0).sum() / features_lens.sum()

    @torch.no_grad()
    def sample(
        self,
        tokens: List[List[int]],
        durations: torch.Tensor,
        num_step: int = 8,
        guidance_scale: float = 1.0,
        speed: float = 1.0,
        t_shift: float = 0.5,
        speaker_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate acoustic features without a reference recording.

        Args:
            tokens: Token IDs for each utterance.
            durations: Target frame counts (B,) at normal speed, before rounding.
            num_step: Number of Euler integration steps.
            guidance_scale: Classifier-free guidance strength, zero disables it.
            speed: Speech rate multiplier. Values above one shorten the output.
            t_shift: Time schedule shift for the Euler solver.
            speaker_ids: Speaker embedding indices (B,) for multi-speaker models.

        Returns:
            Generated features (B, T, F) and their unpadded frame counts (B,).
        """
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError("speed must be positive and finite")
        if num_step < 1 or not 0 < t_shift <= 1:
            raise ValueError("num_step must be positive and t_shift must be in (0, 1]")
        durations = torch.as_tensor(durations, dtype=torch.float32)
        if durations.shape != (len(tokens),) or not tokens:
            raise ValueError("Expected one duration per utterance")
        if not (torch.isfinite(durations) & (durations > 0)).all():
            raise ValueError("Durations must be positive and finite")

        lengths = torch.ceil(durations / speed).long()
        num_frames = int(lengths.max())
        lengths = lengths.to(self.embed.weight.device)
        condition, padding_mask = self.forward_text_condition(
            tokens, lengths, num_frames, speaker_ids
        )
        features = self.solver.sample(
            x=torch.randn_like(condition),
            text_condition=condition,
            speech_condition=None,
            padding_mask=padding_mask,
            num_step=num_step,
            guidance_scale=guidance_scale,
            t_shift=t_shift,
        )
        return features, lengths
