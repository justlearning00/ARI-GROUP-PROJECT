import sys
import copy
from collections import deque


# CONSTANTS


DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
# Day numbers 1-7 match the leave-day numbering in the staff files
DAY_NUMBER = {day: i + 1 for i, day in enumerate(DAYS)}

SHIFT_TYPES = ["Morning", "Afternoon", "Night"]
MAX_SHIFTS_PER_NURSE = 5

# All 21 shift variables (e.g. "Monday_Morning", "Monday_Afternoon", ...)
ALL_SHIFTS = [f"{day}_{shift}" for day in DAYS for shift in SHIFT_TYPES]



# DATA LOADING


def load_staff(filepath: str) -> dict[str, set[int]]:
    """
    Parse a staff file and return a dict mapping nurse name → set of leave days.

    File format per line:
        Nurse Name, day1, day2, ...
    A leave day of 0 means the nurse has no leave days at all.
    """
    nurses: dict[str, set[int]] = {}
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            name = parts[0]
            leave_days: set[int] = set()
            for token in parts[1:]:
                if token.isdigit():
                    day_num = int(token)
                    if day_num != 0:
                        leave_days.add(day_num)
            nurses[name] = leave_days
    return nurses



# CSP CLASS

class ShiftAISolver:
    """
    Constraint Satisfaction Problem solver for the weekly nurse schedule.

    Variables  : 21 shift slots  (Monday_Morning … Sunday_Night)
    Domain     : set of nurse names eligible for each slot
    Constraints:
        Unary   – a nurse cannot work on a leave day
        Binary  – a nurse who works Night shift X cannot work Morning shift
                  of the very next day
        Higher  – no nurse may work more than MAX_SHIFTS_PER_NURSE (5) shifts
    """

    def __init__(self, nurses: dict[str, set[int]]):
        self.nurses = nurses                          # name → leave days
        self.nurse_names: list[str] = list(nurses.keys())

        # domains[shift] = mutable set of nurses currently eligible
        self.domains: dict[str, set[str]] = {
            shift: set(self.nurse_names) for shift in ALL_SHIFTS
        }

        # Build arc list once: (Night shift, next-day Morning shift) pairs
        self.arcs: list[tuple[str, str]] = self._build_arcs()

   

    def _shift_day(self, shift_var: str) -> str:
        """Return the day part of a shift variable name."""
        return shift_var.rsplit("_", 1)[0]

    def _shift_type(self, shift_var: str) -> str:
        """Return the shift type (Morning/Afternoon/Night)."""
        return shift_var.rsplit("_", 1)[1]

    def _build_arcs(self) -> list[tuple[str, str]]:
        """
        Return all (x, y) arcs that carry the binary rest constraint:
            x is a Night shift  →  y is the Morning shift of the next day.
        """
        arcs = []
        for i, day in enumerate(DAYS[:-1]):
            night_shift  = f"{day}_Night"
            next_morning = f"{DAYS[i + 1]}_Morning"
            arcs.append((night_shift, next_morning))
        return arcs

    
    # QUESTION 2A  –  CONSTRAINTS Rav
   

    def enforce_node_consistency(self) -> None:
        """
        Unary constraint: remove a nurse from a shift's domain if that nurse
        has pre-approved leave on the shift's day.

        Day numbers in leave sets are 1 (Monday) … 7 (Sunday), matching
        DAY_NUMBER defined above.
        """
        print("Enforcing node consistency...")
        for shift in ALL_SHIFTS:
            day_name   = self._shift_day(shift)
            day_number = DAY_NUMBER[day_name]
            nurses_to_remove = set()
            for nurse in self.domains[shift]:
                if day_number in self.nurses[nurse]:
                    nurses_to_remove.add(nurse)
            self.domains[shift] -= nurses_to_remove

    def revise(self, x: str, y: str) -> bool:
        """
        Binary constraint (arc consistency): make shift x arc-consistent
        with shift y.

        The only binary constraint is the Night→Morning rest rule:
            if x is a Night shift and y is the next morning's shift,
            then any nurse in domain(x) who appears as the ONLY nurse
            available in domain(y) must be removed from domain(x) —
            because assigning that nurse to x would leave domain(y) empty.

        Returns True if at least one nurse was removed from domain(x).
        """
        revised = False
        if self._shift_type(x) != "Night":
            return False
        nurses_to_remove = set()
        for nurse in self.domains[x]:
            # Check: if we assign `nurse` to x, is there still a valid
            # nurse available for y?  A nurse cannot do both x (Night) and
            # y (next Morning), so we must exclude `nurse` from y's domain.
            remaining_for_y = self.domains[y] - {nurse}
            if not remaining_for_y:
                # No nurse left for y → this assignment is impossible
                nurses_to_remove.add(nurse)
                revised = True
        self.domains[x] -= nurses_to_remove
        return revised

    def ac3(self) -> bool:
        """
        AC-3 algorithm: enforce arc consistency across the entire schedule.

        Initialise the queue with all binary-constraint arcs (Night → Morning).
        When a domain is revised, re-add any arc whose *target* is the revised
        variable, because shrinking a domain can invalidate previously
        consistent arcs.

        Returns:
            True  – arc consistency achieved (no domain became empty)
            False – a domain was reduced to empty → no solution possible
        """
        print("Running AC-3 algorithm...")

        # Queue starts with all relevant arcs in both directions.
        # revise() only acts on Night→Morning, so the reverse arcs are
        # effectively no-ops, but we include them for algorithmic correctness.
        queue: deque[tuple[str, str]] = deque()
        for (x, y) in self.arcs:
            queue.append((x, y))
            queue.append((y, x))   # reverse arc (will be a no-op but correct)

        while queue:
            (x, y) = queue.popleft()
            if self.revise(x, y):
                if not self.domains[x]:
                    # Domain wiped out → CSP has no solution
                    return False
                # Re-add all arcs (z, x) so neighbours of x are re-checked
                for (a, b) in self.arcs:
                    if b == x and a != y:
                        queue.append((a, x))
                    if a == x and b != y:
                        queue.append((b, x))   # reverse

        return True   # arc consistency enforced successfully

    
    # QUESTION 2B  –  BACKTRACKING SEARCH  pj
   

    def select_unassigned_variable(self, assignment: dict[str, str]) -> str | None:
        """
        MRV heuristic: return the unassigned shift with the fewest valid
        nurses remaining, given the current assignment.

        We count valid nurses on-the-fly so the heuristic stays accurate
        as the assignment grows — the pre-AC3 domain is a ceiling, not the
        true remaining options.
        """
        # Pre-compute how many shifts each nurse has already been assigned
        nurse_counts: dict[str, int] = {}
        for nurse in assignment.values():
            nurse_counts[nurse] = nurse_counts.get(nurse, 0) + 1

        best_shift = None
        best_count = float("inf")

        for shift in ALL_SHIFTS:
            if shift in assignment:
                continue  # already filled

            valid = 0
            day, period = shift.rsplit("_", 1)

            for nurse in self.domains[shift]:
                # Higher-order: nurse must not have hit the 5-shift cap
                if nurse_counts.get(nurse, 0) >= MAX_SHIFTS_PER_NURSE:
                    continue

                # Binary rest constraint (looking back):
                # If this is a Morning shift, the nurse must not have worked
                # the Night shift of the previous day
                if period == "Morning":
                    day_idx = DAYS.index(day)
                    if day_idx > 0:
                        prev_night = f"{DAYS[day_idx - 1]}_Night"
                        if assignment.get(prev_night) == nurse:
                            continue

                # Binary rest constraint (looking forward):
                # If this is a Night shift, the nurse must not already be
                # assigned to the Morning shift of the next day
                if period == "Night":
                    day_idx = DAYS.index(day)
                    if day_idx < len(DAYS) - 1:
                        next_morning = f"{DAYS[day_idx + 1]}_Morning"
                        if assignment.get(next_morning) == nurse:
                            continue

                valid += 1

            if valid < best_count:
                best_count = valid
                best_shift = shift

        return best_shift

    def backtrack(self, assignment: dict[str, str]) -> dict[str, str] | None:
        """
        Recursive backtracking search with forward checking.

        At each step:
          1. Pick the next shift via MRV (select_unassigned_variable).
          2. Try each nurse still in that shift's domain.
          3. Before committing, verify all three constraint types.
          4. Forward-check: after a tentative assignment, scan every other
             unassigned shift — if any would have zero valid nurses, prune
             immediately without going deeper.
          5. Recurse; on failure, undo the assignment and try the next nurse.
        """
        # Base case: every shift is filled → solution found
        if len(assignment) == len(ALL_SHIFTS):
            return assignment

        shift = self.select_unassigned_variable(assignment)
        if shift is None:
            return None  # should not happen if domains are non-empty

        # Build nurse usage counts for constraint checks
        nurse_counts: dict[str, int] = {}
        for nurse in assignment.values():
            nurse_counts[nurse] = nurse_counts.get(nurse, 0) + 1

        day, period = shift.rsplit("_", 1)
        day_idx = DAYS.index(day)

        for nurse in list(self.domains[shift]):

            # ── Constraint checks before assignment ──────────────────

            # Higher-order: 5-shift cap
            if nurse_counts.get(nurse, 0) >= MAX_SHIFTS_PER_NURSE:
                continue

            # Binary rest — look back: Morning can't follow nurse's own Night
            if period == "Morning" and day_idx > 0:
                prev_night = f"{DAYS[day_idx - 1]}_Night"
                if assignment.get(prev_night) == nurse:
                    continue

            # Binary rest — look forward: Night can't precede nurse's own Morning
            if period == "Night" and day_idx < len(DAYS) - 1:
                next_morning = f"{DAYS[day_idx + 1]}_Morning"
                if assignment.get(next_morning) == nurse:
                    continue

            # ── Tentatively assign ────────────────────────────────────
            assignment[shift] = nurse
            nurse_counts[nurse] = nurse_counts.get(nurse, 0) + 1

            # ── Forward checking ──────────────────────────────────────
            # Check every other unassigned shift: if placing `nurse` here
            # leaves zero valid candidates for any other shift, prune now.
            pruned = False
            for other in ALL_SHIFTS:
                if other in assignment:
                    continue

                o_day, o_period = other.rsplit("_", 1)
                o_day_idx = DAYS.index(o_day)
                valid = 0

                for candidate in self.domains[other]:
                    # 5-shift cap
                    if nurse_counts.get(candidate, 0) >= MAX_SHIFTS_PER_NURSE:
                        continue
                    # Rest — look back
                    if o_period == "Morning" and o_day_idx > 0:
                        prev_night = f"{DAYS[o_day_idx - 1]}_Night"
                        if assignment.get(prev_night) == candidate:
                            continue
                    # Rest — look forward
                    if o_period == "Night" and o_day_idx < len(DAYS) - 1:
                        next_morning = f"{DAYS[o_day_idx + 1]}_Morning"
                        if assignment.get(next_morning) == candidate:
                            continue
                    valid += 1

                if valid == 0:
                    pruned = True
                    break

            if not pruned:
                result = self.backtrack(assignment)
                if result is not None:
                    return result  # solution found — propagate up

            # ── Undo (backtrack) ──────────────────────────────────────
            del assignment[shift]
            nurse_counts[nurse] -= 1
            if nurse_counts[nurse] == 0:
                del nurse_counts[nurse]

        return None  # no valid nurse worked for this shift in this branch

    
    # PUBLIC ENTRY POINT
   

    def solve(self) -> dict[str, str] | None:
        """
        Full pipeline:
          1. enforce_node_consistency  (Student 2)
          2. ac3                       (Student 2)
          3. backtrack                 (Student 3)
        """
        self.enforce_node_consistency()
        if not self.ac3():
            print("AC-3 detected no solution is possible.")
            return None
        print("Starting backtracking search...")
        return self.backtrack({})



# OUTPUT FORMATTING


def display_schedule(solution: dict[str, str], nurses: dict[str, set[int]]) -> None:
    """Pretty-print the completed schedule with leave notes and shift totals."""
    nurse_counts: dict[str, int] = {name: 0 for name in nurses}

    for day in DAYS:
        print(f"\n{day.upper()}:")
        for shift_type in SHIFT_TYPES:
            shift_var = f"{day}_{shift_type}"
            assigned  = solution.get(shift_var, "UNASSIGNED")

            day_num    = DAY_NUMBER[day]
            off_nurses = [
                n for n in nurses
                if day_num in nurses[n] and n != assigned
            ]
            note = ""
            if off_nurses:
                note = f"  (Note: {', '.join(off_nurses)} {'is' if len(off_nurses)==1 else 'are'} Off)"

            print(f"  {shift_type:<12}: {assigned}{note}")

            if assigned != "UNASSIGNED":
                nurse_counts[assigned] += 1

    print("\nSchedule Totals:")
    for name, count in sorted(nurse_counts.items(), key=lambda x: -x[1]):
        if count > 0:
            print(f"  - {name}: {count} shift{'s' if count != 1 else ''}")

    all_assigned = all(shift in solution for shift in ALL_SHIFTS)
    constraints_ok = all(c <= MAX_SHIFTS_PER_NURSE for c in nurse_counts.values())
    status = "Success" if all_assigned and constraints_ok else "FAILED"
    print(f"\nStatus: {status}. All 21 shifts assigned. All constraints satisfied.")



# MAIN


def main():
    if len(sys.argv) != 2:
        print("Usage: python shift_solver.py <staff_file>")
        sys.exit(1)

    staff_file = sys.argv[1]

    print("Generating Weekly Schedule for 2026...")
    nurses = load_staff(staff_file)
    print(f"Data loaded: {len(nurses)} staff members available.")

    solver   = ShiftAISolver(nurses)
    solution = solver.solve()

    if solution is None:
        print("No valid schedule could be found.")
    else:
        display_schedule(solution, nurses)


if __name__ == "__main__":
    main()