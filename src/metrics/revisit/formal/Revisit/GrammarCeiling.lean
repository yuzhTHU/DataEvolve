import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! The finite search grammar is a tree of unit-cost constants, x, y and binary
+, −, × nodes. Coefficients below are unrestricted real numbers. -/
noncomputable section
open scoped BigOperators
namespace Revisit.GrammarCeiling

inductive Op | plus | minus | times
inductive Expr
  | const (c : ℝ) | x | y | node (op : Op) (l r : Expr)

def Expr.eval : Expr → ℝ → ℝ → ℝ
  | .const c, _, _ => c
  | .x, xx, _ => xx
  | .y, _, yy => yy
  | .node op l r, xx, yy => match op with
    | .plus => l.eval xx yy + r.eval xx yy
    | .minus => l.eval xx yy - r.eval xx yy
    | .times => l.eval xx yy * r.eval xx yy

def Expr.nodes : Expr → ℕ
  | .node _ l r => l.nodes + r.nodes + 1
  | _ => 1

def Expr.leaves : Expr → ℕ
  | .node _ l r => l.leaves + r.leaves
  | _ => 1

def Expr.nx : Expr → ℕ
  | .x => 1
  | .node _ l r => l.nx + r.nx
  | _ => 0

def Expr.ny : Expr → ℕ
  | .y => 1
  | .node _ l r => l.ny + r.ny
  | _ => 0

theorem tree_size (e : Expr) : e.nodes + 1 = 2 * e.leaves ∧ e.nx + e.ny ≤ e.leaves := by
  induction e with
  | const | x | y => simp [Expr.nodes, Expr.leaves, Expr.nx, Expr.ny]
  | node _ l r hl hr =>
    simp only [Expr.nodes, Expr.nx, Expr.ny, Expr.leaves]
    omega

structure Term where
  a : ℕ
  b : ℕ
  c : ℝ

def Term.value (t : Term) (x y : ℝ) : ℝ := t.c * x ^ t.a * y ^ t.b
def Term.neg (t : Term) : Term := ⟨t.a, t.b, -t.c⟩
def Term.mul (t u : Term) : Term := ⟨t.a + u.a, t.b + u.b, t.c * u.c⟩

def evalTerms (x y : ℝ) : List Term → ℝ
  | [] => 0
  | t :: ts => t.value x y + evalTerms x y ts

private theorem eval_append (x y : ℝ) (l r : List Term) :
    evalTerms x y (l ++ r) = evalTerms x y l + evalTerms x y r := by
  induction l with
  | nil => simp [evalTerms]
  | cons t ts ih => simp [evalTerms, ih, add_assoc]

private theorem eval_neg (x y : ℝ) (l : List Term) :
    evalTerms x y (l.map Term.neg) = -evalTerms x y l := by
  induction l with
  | nil => simp [evalTerms]
  | cons t ts ih => simp only [List.map_cons, evalTerms, ih, Term.value, Term.neg]; ring

private theorem eval_times (x y : ℝ) (t : Term) (r : List Term) :
    evalTerms x y (r.map t.mul) = t.value x y * evalTerms x y r := by
  induction r with
  | nil => simp [evalTerms]
  | cons u us ih =>
    simp only [List.map_cons, evalTerms, ih, Term.mul, Term.value, pow_add]
    ring

private theorem eval_product (x y : ℝ) (l r : List Term) :
    evalTerms x y (l.flatMap fun t => r.map t.mul) = evalTerms x y l * evalTerms x y r := by
  induction l with
  | nil => simp [evalTerms]
  | cons t ts ih =>
    simp only [List.flatMap_cons, eval_append, eval_times, ih, evalTerms, add_mul]

def Expr.terms : Expr → List Term
  | .const c => [⟨0, 0, c⟩]
  | .x => [⟨1, 0, 1⟩]
  | .y => [⟨0, 1, 1⟩]
  | .node op l r => match op with
    | .plus => l.terms ++ r.terms
    | .minus => l.terms ++ r.terms.map Term.neg
    | .times => l.terms.flatMap fun t => r.terms.map t.mul

theorem expansion_correct (e : Expr) (x y : ℝ) :
    evalTerms x y e.terms = e.eval x y := by
  induction e with
  | const | x | y => simp [Expr.terms, evalTerms, Term.value, Expr.eval]
  | node op l r hl hr =>
    cases op <;> simp [Expr.terms, Expr.eval, eval_append, eval_neg, eval_product, hl, hr, sub_eq_add_neg]

theorem term_exponents (e : Expr) : ∀ t ∈ e.terms, t.a ≤ e.nx ∧ t.b ≤ e.ny := by
  induction e with
  | const | x | y => simp [Expr.terms, Expr.nx, Expr.ny]
  | node op l r hl hr =>
    intro t ht
    simp only [Expr.nx, Expr.ny]
    cases op with
    | plus =>
      rcases List.mem_append.mp ht with h | h
      · obtain ⟨_,_⟩ := hl _ h; omega
      · obtain ⟨_,_⟩ := hr _ h; omega
    | minus =>
      rcases List.mem_append.mp ht with h | h
      · obtain ⟨_,_⟩ := hl _ h; omega
      · obtain ⟨u, hu, rfl⟩ := List.mem_map.mp h
        obtain ⟨_,_⟩ := hr _ hu
        simp only [Term.neg]; omega
    | times =>
      obtain ⟨u, hu, hv⟩ := List.mem_flatMap.mp ht
      obtain ⟨v, hvTerm, rfl⟩ := List.mem_map.mp hv
      obtain ⟨_,_⟩ := hl _ hu
      obtain ⟨_,_⟩ := hr _ hvTerm
      simp only [Term.mul]; omega

/-- The nine rectangles (a,8−a), a=0,…,8, cover all size-at-most-15 trees.
A single rectangle covers every monomial of a given expression simultaneously. -/
theorem rectangle_of_budget (e : Expr) {budget : ℕ} (he : e.nodes + 1 ≤ 2*budget) :
    ∃ a ≤ budget, ∀ t ∈ e.terms, t.a ≤ a ∧ t.b ≤ budget-a := by
  have ⟨_,_⟩ := tree_size e
  refine ⟨e.nx, by omega, ?_⟩
  intro t ht
  obtain ⟨ha,hb⟩ := term_exponents e t ht
  exact ⟨ha, by omega⟩

variable {I : Type*} [Fintype I]

private theorem orthogonal_expansion (x y z : I → ℝ) (l : List Term) {a b : ℕ}
    (hs : ∀ t ∈ l, t.a ≤ a ∧ t.b ≤ b)
    (ho : ∀ p ≤ a, ∀ q ≤ b, (∑ i, z i * ((x i)^p * (y i)^q)) = 0) :
    (∑ i, z i * evalTerms (x i) (y i) l) = 0 := by
  induction l with
  | nil => simp [evalTerms]
  | cons t ts ih =>
    obtain ⟨ha,hb⟩ := hs t (by simp)
    have tail := ih (fun s ht => hs s (List.mem_cons_of_mem _ ht))
    simp only [evalTerms, mul_add, Finset.sum_add_distrib, tail, add_zero]
    calc
      _ = t.c * ∑ i, z i * ((x i)^t.a * (y i)^t.b) := by
        rw [Finset.mul_sum]; apply Finset.sum_congr rfl; intro i _; unfold Term.value; ring
      _ = 0 := by rw [ho _ ha _ hb, mul_zero]

def SSE (target pred : I → ℝ) : ℝ := ∑ i, (target i - pred i)^2

/-- If p has least-squares projection residual on a covering rectangle, then no
grammar formula in that rectangle can have a smaller sample SSE. Only residual
orthogonality to p and to the columns is needed, including rank-deficient designs. -/
theorem projection_lower (x y target pred : I → ℝ) (e : Expr) {a b : ℕ}
    (hs : ∀ t ∈ e.terms, t.a ≤ a ∧ t.b ≤ b)
    (ho : ∀ j ≤ a, ∀ k ≤ b, (∑ i, (target i - pred i) * ((x i)^j * (y i)^k)) = 0)
    (hp : (∑ i, (target i - pred i)*pred i) = 0) :
    SSE target pred ≤ SSE target (fun i => e.eval (x i) (y i)) := by
  have hf := orthogonal_expansion x y (fun i => target i - pred i) e.terms hs ho
  simp only [expansion_correct] at hf
  have cross : (∑ i, (target i - pred i) * (pred i - e.eval (x i) (y i))) = 0 := by
    simp only [mul_sub, Finset.sum_sub_distrib, hp, hf, sub_self]
  have expand : SSE target (fun i => e.eval (x i) (y i)) =
      SSE target pred + ∑ i, (pred i - e.eval (x i) (y i))^2 +
        2*∑ i, (target i - pred i) * (pred i - e.eval (x i) (y i)) := by
    unfold SSE
    rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl; intro i _; ring
  rw [expand, cross, mul_zero, add_zero]
  exact le_add_of_nonneg_right (Finset.sum_nonneg (fun i _ => sq_nonneg _))

/-- End-to-end certificate for all budgeted trees. Choosing B to be the smallest
of the rectangle projection SSEs satisfies hmin. Setting budget=8 covers maxsize=15. -/
theorem grammar_budget_sse_lower (x y target : I → ℝ) (proj : ℕ → I → ℝ)
    {budget : ℕ} {B : ℝ}
    (hmin : ∀ a ≤ budget, B ≤ SSE target (proj a))
    (ho : ∀ a ≤ budget, ∀ j ≤ a, ∀ k ≤ budget-a,
      (∑ i, (target i - proj a i) * ((x i)^j * (y i)^k)) = 0)
    (hp : ∀ a ≤ budget, (∑ i, (target i - proj a i)*proj a i) = 0)
    (e : Expr) (he : e.nodes + 1 ≤ 2*budget) :
    B ≤ SSE target (fun i => e.eval (x i) (y i)) := by
  obtain ⟨a,ha,hs⟩ := rectangle_of_budget e he
  exact (hmin a ha).trans (projection_lower x y target (proj a) e hs (ho a ha) (hp a ha))

end Revisit.GrammarCeiling
