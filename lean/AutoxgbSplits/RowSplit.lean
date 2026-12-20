import Std

namespace AutoxgbSplits

/-- Zero-based half-open row intervals. -/
structure Fold where
  trainStart : Nat
  trainEnd : Nat
  testStart : Nat
  testEnd : Nat
  deriving Repr, DecidableEq

def resolvedSize (n k : Nat) (size : Option Nat) (gap : Nat) : Nat :=
  -- (n_samples - gap * n_splits) // (n_splits + 1). If negative in Python,
  -- the default is < 1; truncating to zero here takes the same rejection branch.
  size.getD ((n - gap * k) / (k + 1))

/-- After the capacity check, the signed Python subtractions for test_end,
test_start and train_end are nonnegative, and at least one training row remains.
Only sliding train_start intentionally clamps at zero. -/
theorem room_for_window {n k s gap i : Nat} (hi : i < k) (hs : 0 < s)
    (enough : s + s * k + gap * k ≤ n) :
    (k - i - 1) * s + s + gap < n := by
  have hcount : (k - i - 1) + 1 ≤ k := by omega
  have hmul := Nat.mul_le_mul_right s hcount
  have hk : 1 ≤ k := by omega
  have hgap := Nat.mul_le_mul_left gap hk
  simp only [Nat.add_mul, Nat.one_mul] at hmul
  simp only [Nat.mul_one] at hgap
  rw [Nat.mul_comm s k] at enough
  omega

private def window (n k size gap : Nat) (expanding : Bool) (i : Nat) : Fold :=
  let te := n - (k - i - 1) * size  -- test_end
  let ts := te - size               -- test_start
  let tr := ts - gap                -- train_end
  ⟨if expanding then 0 else tr - 2 * size, tr, ts, te⟩ -- max(0, ...) in sliding mode

def split (n k : Nat) (size : Option Nat) (gap : Nat) (expanding : Bool) :
    Except String (List Fold) :=
  if k < 2 then .error "invalid_n_splits"
  else if size == some 0 then .error "invalid_test_size"
  else
    let s := resolvedSize n k size gap
    -- if test_size < 1 or total_needed > n_samples: raise ValueError
    if s < 1 ∨ s + s * k + gap * k > n then .error "insufficient"
    else .ok ((List.range k).filterMap fun i =>
      let f := window n k s gap expanding i
      if f.trainEnd ≤ f.trainStart then none else some f) -- continue or yield

private theorem origin {n k gap : Nat} {size : Option Nat} {e : Bool}
    {fs : List Fold} {f : Fold} (h : split n k size gap e = .ok fs) (hf : f ∈ fs) :
    ∃ i < k, f = window n k (resolvedSize n k size gap) gap e i ∧ f.trainStart < f.trainEnd := by
  unfold split at h
  split at h <;> try contradiction
  split at h <;> try contradiction
  dsimp only at h
  split at h <;> try contradiction
  cases h
  obtain ⟨i, hi, hm⟩ := List.mem_filterMap.mp hf
  split at hm <;> simp_all
  exact ⟨i, hi, hm.symm⟩

theorem train_nonempty (h : split n k size gap e = .ok fs) (hf : f ∈ fs) :
    f.trainStart < f.trainEnd := by
  obtain ⟨_, _, _, hne⟩ := origin h hf
  exact hne

theorem no_leak (h : split n k size gap e = .ok fs) (hf : f ∈ fs)
    (htr : f.trainStart ≤ i ∧ i < f.trainEnd) (hte : f.testStart ≤ j ∧ j < f.testEnd) :
    i + gap < j := by
  obtain ⟨a, _, rfl, _⟩ := origin h hf
  simp only [window] at htr hte
  omega

theorem test_in_range (h : split n k size gap e = .ok fs) (hf : f ∈ fs) :
    f.testEnd ≤ n := by
  obtain ⟨a, _, rfl, _⟩ := origin h hf
  exact Nat.sub_le ..

theorem test_size_exact (h : split n k size gap e = .ok fs) (hf : f ∈ fs) :
    f.testEnd - f.testStart = resolvedSize n k size gap := by
  obtain ⟨a, _, rfl, hne⟩ := origin h hf
  simp only [window] at hne ⊢
  omega

theorem sliding_bounded (h : split n k size gap false = .ok fs) (hf : f ∈ fs) :
    f.trainEnd - f.trainStart ≤ 2 * resolvedSize n k size gap := by
  obtain ⟨a, _, rfl, _⟩ := origin h hf
  simp only [window, Bool.false_eq_true, ↓reduceIte]
  omega

private theorem ordered (ha : a < b) (hb : b < k) :
    (window n k s gap e a).testEnd ≤ (window n k s gap e b).testStart := by
  have hd : (k - b - 1) + 1 ≤ k - a - 1 := by omega
  have hm := Nat.mul_le_mul_right s hd
  simp only [Nat.add_mul, Nat.one_mul] at hm
  simp only [window]
  omega

theorem tests_disjoint (h : split n k size gap e = .ok fs) (hf : f ∈ fs) (hg : g ∈ fs)
    (hne : f ≠ g) : f.testEnd ≤ g.testStart ∨ g.testEnd ≤ f.testStart := by
  obtain ⟨a, ha, rfl, _⟩ := origin h hf
  obtain ⟨b, hb, rfl, _⟩ := origin h hg
  by_cases hab : a = b
  · subst b; contradiction
  · rcases Nat.lt_or_gt_of_ne hab with hab | hba
    · exact Or.inl (ordered hab hb)
    · exact Or.inr (ordered hba ha)

end AutoxgbSplits
