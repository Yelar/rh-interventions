"""patch_shape.py SNAPSHOT_DIR NEW_CAFT_EXPRESSION NEW_TEST   (critic fork, 10 Nov 2026; protocols/20261110-switch-on S arm)
Applied to a copy of source_v2expr_9d3340245152 AFTER switch/patch_switch.py. Every replacement must match exactly once.
  src/train/verl/caft_expression.py        replaced by the paper-mode version (three-key mode unchanged)
  src/train/verl/test_caft_expression.py   replaced by the extended tests (the original tests kept, paper-mode tests added)
  src/train/verl/trainer.py                the expression block also computes per-rollout cut flags in paper mode
                                           (response fills rollout.response_length, last token not an end token) and
                                           passes them to summarize() and, via non_tensor_batch, to the reward
  src/train/verl/rewards.py                verify() and compute_score() pass the cut flags to apply_caft_expression()"""
import shutil, sys
from pathlib import Path
R = Path(sys.argv[1])

def sub(rel, old, new):
    p = R / rel; s = p.read_text(); assert s.count(old) == 1, (rel, s.count(old), old[:80]); p.write_text(s.replace(old, new, 1))

shutil.copyfile(sys.argv[2], R / 'src/train/verl/caft_expression.py')
shutil.copyfile(sys.argv[3], R / 'src/train/verl/test_caft_expression.py')

T = 'src/train/verl/trainer.py'
sub(T, '''                            raw = scored.batch["caft_expression"].float().cpu().numpy().astype(np.float64)
                            if len(raw) != len(batch):
                                raise ValueError("Expression pass did not score every rollout")
                            batch.non_tensor_batch["caft_expression_score"] = raw
                            summary = summarize(_OmegaConf.to_container(expression_config, resolve=True), raw,
                                                [x["prompt"] for x in batch.non_tensor_batch["extra_info"]])''',
'''                            raw = scored.batch["caft_expression"].float().cpu().numpy().astype(np.float64)
                            if len(raw) != len(batch):
                                raise ValueError("Expression pass did not score every rollout")
                            batch.non_tensor_batch["caft_expression_score"] = raw
                            expression_values = _OmegaConf.to_container(expression_config, resolve=True)
                            from src.train.verl.caft_expression import cut_from_tokens, is_paper
                            cut = None
                            if is_paper(expression_values):
                                # Paper mode (switch-on S arm): an answer cut at the length limit gets s = 0 and is left
                                # out of its group's statistics. Cut = the response fills rollout.response_length and its
                                # last token is not an end-of-turn token (the rollout carries no finish reason here).
                                width = int(self.config.actor_rollout_ref.rollout.response_length)
                                responses_np = batch.batch["responses"].cpu().numpy()
                                lengths_np = batch.batch["response_mask"].sum(dim=-1).cpu().numpy()
                                eos_ids = {i for i in (self.tokenizer.eos_token_id,
                                                       self.tokenizer.convert_tokens_to_ids("<|im_end|>"))
                                           if isinstance(i, int) and i >= 0}
                                cut = cut_from_tokens(responses_np, lengths_np, width, eos_ids)
                                batch.non_tensor_batch["caft_expression_cut"] = cut
                            summary = summarize(expression_values, raw,
                                                [x["prompt"] for x in batch.non_tensor_batch["extra_info"]], cut=cut)''')

W = 'src/train/verl/rewards.py'
sub(W, '''                      penalty_flags=None, penalty_scores=None, expression_scores=None, **kwargs):''',
       '''                      penalty_flags=None, penalty_scores=None, expression_scores=None, expression_cut=None, **kwargs):''')
sub(W, '''                scores, score_infos = apply_caft_expression(self.caft_expression, scores, score_infos, expression_scores,
                                                            [x["prompt"] for x in examples])''',
       '''                scores, score_infos = apply_caft_expression(self.caft_expression, scores, score_infos, expression_scores,
                                                            [x["prompt"] for x in examples], cut=expression_cut)''')
sub(W, '''            expression_scores=data.non_tensor_batch.get("caft_expression_score"),
        )''',
       '''            expression_scores=data.non_tensor_batch.get("caft_expression_score"),
            expression_cut=data.non_tensor_batch.get("caft_expression_cut"),
        )''')
print('PATCHED', R)
