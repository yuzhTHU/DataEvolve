import Revisit.ResolutionCeiling

/-! Hidden-resolution diagnostics. Population algebra only; a delete-block
standard error is not a premise supplied by this file. -/
namespace Revisit.HiddenLayer
open scoped BigOperators
noncomputable section

/-- Missing even the revealed level rules out the preceding full-tail budget. -/
theorem revealed_miss_refutes {coarse mid revealed full : ℝ}
    (hle : revealed ≤ full) (hmiss : 0 < revealed - 2*mid + coarse) :
    ¬ full-mid ≤ mid-coarse := by linarith

/-- Any attained population score supplies the same test without resolving a finer grid. -/
theorem witness_miss_refutes {V wf wc witnessLoss bestLoss : ℝ}
    (hv : 0 < V) (hbest : bestLoss ≤ witnessLoss)
    (hmiss : 0 < (2*wf-wc-witnessLoss)/V) :
    2*(1-wf/V)-(1-wc/V) < 1-bestLoss/V := by
  rw [sub_div, sub_div, mul_div_assoc] at hmiss
  linarith only [hmiss, div_le_div_of_nonneg_right hbest hv.le]

/-- Switching to one on failed audits preserves every previous upper coverage
event, without requiring independence of the flag. -/
theorem fallback_preserves {score bound : ℝ} (h : score ≤ bound) (h1 : score ≤ 1)
    (flag : Bool) : score ≤ (if flag then 1 else bound) := by cases flag <;> assumption

private def sign (b : Bool) : ℝ := if b then 1 else -1
private def response (k : ℝ) (i j l : Bool) := 2*sign i + sign j + k*sign l
private def mse (k : ℝ) (f : Bool → Bool → Bool → ℝ) :=
  (∑ i : Bool, ∑ j : Bool, ∑ l : Bool, (response k i j l - f i j l)^2) / 8

/-- Three independent uniform signs. Revealing the first, then the second,
gives exactly the cell means used in the risk calculation below. -/
theorem hidden_means (k : ℝ) (i j : Bool) :
    ((∑ a : Bool, ∑ b : Bool, ∑ c : Bool, response k a b c)/8 = 0) ∧
    ((∑ b : Bool, ∑ c : Bool, response k i b c)/4 = 2*sign i) ∧
    ((∑ c : Bool, response k i j c)/2 = 2*sign i+sign j) := by
  cases i <;> cases j <;> norm_num [response, sign, Fintype.sum_bool]
  all_goals repeat' constructor
  all_goals ring

theorem hidden_risks (k : ℝ) :
    mse k (fun _ _ _ => 0) = 5+k^2 ∧
    mse k (fun i _ _ => 2*sign i) = 1+k^2 ∧
    mse k (fun i j _ => 2*sign i+sign j) = k^2 ∧
    mse k (response k) = 0 := by
  unfold mse
  norm_num [response, sign, Fintype.sum_bool]
  repeat' constructor
  all_goals ring

/-- The hidden level passes *strictly*. For k²>1 the extrapolation from the last
two visible levels still misses the full score 1 (and tends to 0 for large k). -/
theorem strict_pass_can_miss {k : ℝ} (hk : 1 < k^2) :
    let mid := 4/(5+k^2)
    let fine := 5/(5+k^2)
    (fine < 2*mid) ∧ (2*fine-mid < 1) := by
  dsimp
  have hd : 0 < 5+k^2 := by linarith [sq_nonneg k]
  rw [show 2*(4/(5+k^2)) = 8/(5+k^2) by ring,
      show 2*(5/(5+k^2)) - 4/(5+k^2) = 6/(5+k^2) by ring,
      div_lt_div_iff_of_pos_right hd, div_lt_one hd]
  constructor <;> linarith

end
end Revisit.HiddenLayer
