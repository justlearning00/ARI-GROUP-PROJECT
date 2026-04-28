"""
test_2a_constraints.py
Run with:  python test_2a_constraints.py
"""

import sys
sys.path.insert(0, ".")
from Shift_solver import ShiftAISolver, load_staff, ALL_SHIFTS, DAY_NUMBER, DAYS


# helpers 

def make_solver(nurses: dict) -> ShiftAISolver:
    return ShiftAISolver(nurses)


def section(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)


# Test 1: enforce_node_consistency 

section("TEST 1 — enforce_node_consistency")

# Nurse A is on leave day 1 (Monday), Nurse B has no leave
nurses = {"Nurse_A": {1}, "Nurse_B": set()}
solver = make_solver(nurses)
solver.enforce_node_consistency()

monday_morning = solver.domains["Monday_Morning"]
assert "Nurse_A" not in monday_morning, \
    "FAIL: Nurse_A should be removed from Monday_Morning (leave day 1)"
assert "Nurse_B" in monday_morning, \
    "FAIL: Nurse_B should remain in Monday_Morning (no leave)"
print("✓ Nurse on leave is removed from that day's shifts.")

# Monday_Afternoon and Monday_Night should also exclude Nurse_A
for shift_type in ["Afternoon", "Night"]:
    shift = f"Monday_{shift_type}"
    assert "Nurse_A" not in solver.domains[shift], \
        f"FAIL: Nurse_A should be absent from {shift}"
print("✓ Nurse removed from ALL shift types on their leave day.")

# Tuesday shifts should still contain Nurse_A (leave is only day 1)
assert "Nurse_A" in solver.domains["Tuesday_Morning"], \
    "FAIL: Nurse_A should be available on Tuesday (leave day 1 = Monday only)"
print("✓ Nurse remains available on non-leave days.")

#  Test 2: revise 

section("TEST 2 — revise")

# Scenario: only one nurse available in the next-morning domain
# If that same nurse is also in the night domain, she must be removed from night
nurses2 = {"Nurse_X": set(), "Nurse_Y": set()}
solver2 = make_solver(nurses2)

# Artificially narrow the domains
solver2.domains["Monday_Night"]    = {"Nurse_X", "Nurse_Y"}
solver2.domains["Tuesday_Morning"] = {"Nurse_X"}   # only Nurse_X here

revised = solver2.revise("Monday_Night", "Tuesday_Morning")
assert revised, "FAIL: revise should return True (domain was changed)"
assert "Nurse_Y" in solver2.domains["Monday_Night"], \
    "FAIL: Nurse_Y should remain in Monday_Night"
assert "Nurse_X" not in solver2.domains["Monday_Night"], \
    "FAIL: Nurse_X must be removed from Monday_Night (would empty Tuesday_Morning)"
print("✓ revise removes nurse from Night when she's the only option next Morning.")

# Scenario: two nurses in next morning → no removal needed
solver3 = make_solver(nurses2)
solver3.domains["Monday_Night"]    = {"Nurse_X", "Nurse_Y"}
solver3.domains["Tuesday_Morning"] = {"Nurse_X", "Nurse_Y"}
revised3 = solver3.revise("Monday_Night", "Tuesday_Morning")
assert not revised3, "FAIL: revise should return False (no removal needed)"
print("✓ revise returns False when no removal is necessary.")

# Non-Night → Morning arc should be a no-op
solver4 = make_solver(nurses2)
solver4.domains["Monday_Morning"]  = {"Nurse_X", "Nurse_Y"}
solver4.domains["Tuesday_Morning"] = {"Nurse_X"}
revised4 = solver4.revise("Monday_Morning", "Tuesday_Morning")
assert not revised4, "FAIL: revise should be no-op for non-Night arcs"
print("✓ revise is a no-op for non-Night shift arcs.")

# Test 3: ac3 

section("TEST 3 — ac3")

# Run ac3 on the real small staff file
nurses_real = load_staff("staff_small.txt")
solver_real = ShiftAISolver(nurses_real)
solver_real.enforce_node_consistency()
result = solver_real.ac3()

assert result is True, "FAIL: ac3 should return True for a solvable staff file"
print("✓ ac3 returns True for a valid, solvable staff dataset.")

# All domains should be non-empty after AC-3
for shift in ALL_SHIFTS:
    assert len(solver_real.domains[shift]) > 0, \
        f"FAIL: domain for {shift} is empty after ac3 — unsolvable!"
print("✓ No domain is empty after ac3 (all shifts still have candidates).")

# Spot-check: after AC-3, no Night nurse is the ONLY nurse in next Morning
for i, day in enumerate(DAYS[:-1]):
    night   = f"{day}_Night"
    morning = f"{DAYS[i+1]}_Morning"
    for nurse in solver_real.domains[night]:
        remaining = solver_real.domains[morning] - {nurse}
        assert remaining, (
            f"FAIL: {nurse} in {night} would leave {morning} empty — "
            "arc consistency violated!"
        )
print("✓ Night → Morning arc consistency holds for all day transitions.")

#  Done 
section("ALL TESTS PASSED ✓")
print("Question 2A (constraints) is working correctly.\n")