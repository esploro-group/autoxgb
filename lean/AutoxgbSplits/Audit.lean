import AutoxgbSplits.RowSplit

/-- info: 'AutoxgbSplits.no_leak' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms AutoxgbSplits.no_leak
-- Also display the audited result in the CI log.
#print axioms AutoxgbSplits.no_leak
#print axioms AutoxgbSplits.test_in_range
#print axioms AutoxgbSplits.train_nonempty
#print axioms AutoxgbSplits.test_size_exact
#print axioms AutoxgbSplits.tests_disjoint
#print axioms AutoxgbSplits.sliding_bounded
