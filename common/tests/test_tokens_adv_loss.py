"""Token/char alignment with the real STP tokenizer, the outcome advantage and the loss."""
import os

import numpy as np
import pytest

from common.advantages import outcome_advantage
from common.tokens import token_covering

TOK = os.environ.get("ARL_TOKENIZER", "/data/models/STP_model_Lean_0320")


@pytest.fixture(scope="module")
def tok():
    if not os.path.exists(os.path.join(TOK, "tokenizer.json")):
        pytest.skip("set ARL_TOKENIZER to a directory with the STP tokenizer")
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(TOK)


PROOFS = [
    "\n  have h₃ : 0 ≤ √3 := Real.sqrt_nonneg 3\n  nlinarith [sq_nonneg (a - b), h₃]\n  <;> linarith",
    "\n  intro x hx\n  rcases hx with ⟨h₁, h₂⟩\n  simp_all [Finset.sum_range_succ, ℝ]\n```\nok",
    "\n  norm_num [Nat.factorial] at h ⊢ -- ≤ ≥ ∀ ∃ λ ↦ ⟨⟩",
]


def test_canonical_text_matches_decode_and_offsets_partition(tok):
    from common.tokens import TokenBytes, text_and_offsets
    tb = TokenBytes(tok)
    assert tb.byte_level
    for p in PROOFS:
        ids = tok(p, add_special_tokens=False).input_ids + [tok.eos_token_id]
        text, offs = text_and_offsets(ids, tb)
        assert text == p == tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        assert offs[0][0] == 0 and offs[-1] == (len(p), len(p))
        assert all(a[1] == b[0] for a, b in zip(offs, offs[1:]))
        for k, (s, e) in enumerate(offs[:-1]):
            assert text[s:e] in tok.decode([ids[k]]) or tok.decode([ids[k]]) == "�"


def test_truncated_multibyte_char_is_dropped(tok):
    from common.tokens import TokenBytes, text_and_offsets
    tb = TokenBytes(tok)
    ids = tok("\n  exact ⟨h₁, h₂⟩", add_special_tokens=False).input_ids
    full, _ = text_and_offsets(ids, tb)
    for cut in range(1, len(ids)):
        text, offs = text_and_offsets(ids[:cut], tb)
        assert full.startswith(text) and "�" not in text and offs[-1][1] == len(text)


def test_first_token_of_tactic_is_its_keyword(tok):
    from common.tokens import TokenBytes, text_and_offsets
    tb = TokenBytes(tok)
    p = PROOFS[0]
    ids = tok(p, add_special_tokens=False).input_ids
    text, offs = text_and_offsets(ids, tb)
    for kw, at in (("have", text.index("have")), ("nlinarith", text.index("nlinarith")),
                   ("linarith", text.rindex("linarith"))):
        piece = tok.decode([ids[token_covering(offs, at)]]).strip()
        assert piece and kw.startswith(piece)


def test_outcome_advantage_numbers():
    a = outcome_advantage([1, 0, 0, 0])
    assert np.allclose(a, [1.5, -0.5, -0.5, -0.5], atol=1e-3)
    assert np.allclose(outcome_advantage([1, 1, 1, 1]), 0) and np.allclose(outcome_advantage([0, 0, 0, 0]), 0)


def test_loss_matches_token_mean_and_trl_terms():
    torch = pytest.importorskip("torch")
    from common.loss import policy_loss
    g = torch.Generator().manual_seed(0)
    B, T = 6, 9
    logp = (-torch.rand(B, T, generator=g) * 3).requires_grad_(True)
    ref = -torch.rand(B, T, generator=g) * 3
    adv = torch.randn(B, T, generator=g)
    mask = (torch.rand(B, T, generator=g) > 0.3).float()
    n = float(mask.sum())
    total = sum(policy_loss(logp[i:i + 2], logp[i:i + 2].detach(), ref[i:i + 2], adv[i:i + 2], mask[i:i + 2],
                            0.04, 0.2, 0.28, n)[0] for i in range(0, B, 2))
    total.backward()
    g1 = logp.grad.clone()
    logp.grad = None
    kl = torch.exp(ref - logp) - (ref - logp) - 1
    trl = ((-adv * torch.exp(logp - logp.detach()) + 0.04 * kl) * mask).sum() / mask.sum()
    trl.backward()
    assert torch.allclose(total, trl, atol=1e-6) and torch.allclose(g1, logp.grad, atol=1e-6)
    assert torch.allclose(g1, ((-adv + 0.04 * (1 - torch.exp(ref - logp.detach()))) * mask / n), atol=1e-6)


def test_unknown_and_out_of_range_ids_do_not_crash(tok):
    from common.tokens import TokenBytes, text_and_offsets
    tb = TokenBytes(tok)
    ids = tok("\n  simp", add_special_tokens=False).input_ids + [len(tok) + 5, tok.eos_token_id]
    text, offs = text_and_offsets(ids, tb)
    assert text == "\n  simp" and len(offs) == len(ids) and tb.unknown == 1
