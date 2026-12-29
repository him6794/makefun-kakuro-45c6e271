import os
from itertools import combinations

# Exact Kakuro solver: precompute, for every (run length, sum), the digit
# combinations (distinct digits 1-9). Constraint propagation on a worklist
# of runs: a run's consistent combinations narrow each cell's domain; MRV
# branching on the least-constrained unassigned cell finishes the search.
# Every puzzle has exactly one solution.

_FULL = 0x1FF  # bits 0..8 = digits 1..9

# _COMBOS[(length, sum)] = list of digit bitmasks
_COMBOS = {}
for _length in range(1, 10):  # length-1 runs: digit == clue (REVISE lane-7 cycle329)
    for _combo in combinations(range(1, 10), _length):
        _mask = 0
        for _d in _combo:
            _mask |= 1 << (_d - 1)
        _COMBOS.setdefault((_length, sum(_combo)), []).append(_mask)


def _popcount(x):
    return x.bit_count()


def solve_grid(grid, height, width):
    """Return solved grid as list of rows (token lists), or None."""
    cell_id = [[-1] * width for _ in range(height)]
    cells = []  # (r, c) of white cells
    for r in range(height):
        for c in range(width):
            if grid[r][c] == ".":
                cell_id[r][c] = len(cells)
                cells.append((r, c))
    if not cells:
        return [row[:] for row in grid]

    runs = []  # (list of cell indices, combo masks list)
    cell_runs = [[] for _ in cells]  # cell index -> run indices
    for r in range(height):
        for c in range(width):
            tok = grid[r][c]
            if "\\" not in tok:
                continue
            down_s, _, right_s = tok.partition("\\")
            # across run to the right
            if right_s != "-":
                run_cells = []
                cc = c + 1
                while cc < width and grid[r][cc] == ".":
                    run_cells.append(cell_id[r][cc])
                    cc += 1
                if run_cells:
                    rid = len(runs)
                    runs.append((run_cells, _COMBOS[(len(run_cells), int(right_s))]))
                    for ci in run_cells:
                        cell_runs[ci].append(rid)
            # down run below
            if down_s != "-":
                run_cells = []
                rr = r + 1
                while rr < height and grid[rr][c] == ".":
                    run_cells.append(cell_id[rr][c])
                    rr += 1
                if run_cells:
                    rid = len(runs)
                    runs.append((run_cells, _COMBOS[(len(run_cells), int(down_s))]))
                    for ci in run_cells:
                        cell_runs[ci].append(rid)

    n = len(cells)

    def _matchable(run_cells, combo, domains, fixed_ci, fixed_bit):
        """True if the combo digits can be bijectively assigned to the run
        cells respecting domains, with fixed_ci taking fixed_bit."""
        others = []
        for ci in run_cells:
            if ci != fixed_ci:
                _dm = domains[ci] & combo
                others.append((_dm.bit_count(), _dm, ci))
        if len(others) > 2:
            others.sort()
        available = combo & ~fixed_bit
        if len(others) == 1:
            return (others[0][1] & available) == available
        if len(others) == 2:
            _a = others[0][1] & available
            return bool(_a) and bool(others[1][1] & available) \
                and (_a | (others[1][1] & available)) == available

        def dfs(k, avail):
            if k == len(others):
                return avail == 0
            d = others[k][1] & avail
            while d:
                bit = d & -d
                d ^= bit
                if dfs(k + 1, avail & ~bit):
                    return True
            return False

        return dfs(0, available)

    def propagate(domains, queue):
        """Narrow domains in place using runs in queue (a list used as a
        stack of run ids, with duplicates allowed). Return False on
        contradiction."""
        in_queue = [False] * len(runs)
        for rid in queue:
            in_queue[rid] = True
        stack = list(queue)
        while stack:
            rid = stack.pop()
            in_queue[rid] = False
            run_cells, combos = runs[rid]
            possible = [0] * len(run_cells)  # per-cell digit union
            any_combo = False
            _union = 0
            for ci in run_cells:
                _union |= domains[ci]
            for mask in combos:
                # cheap filters: assigned cells in combo, every cell can
                # take some digit, every digit can go somewhere
                ok = True
                if mask & ~_union:
                    continue
                for ci in run_cells:
                    if not (mask & domains[ci]):
                        ok = False
                        break
                if not ok:
                    continue
                any_combo = True
                # per-cell possibilities via matching with the cell fixed
                for pos, ci in enumerate(run_cells):
                    d = domains[ci] & mask
                    if d and (d & (d - 1)) == 0:
                        # singleton domain: combo already covers this cell
                        possible[pos] |= d
                        continue
                    if (possible[pos] & d) == d:
                        continue
                    while d:
                        bit = d & -d
                        d ^= bit
                        if _matchable(run_cells, mask, domains, ci, bit):
                            possible[pos] |= bit
                            if (possible[pos] & d) == d:
                                break
            if not any_combo:
                return False
            for pos, ci in enumerate(run_cells):
                if possible[pos] == 0:
                    return False
                new_d = domains[ci] & possible[pos]
                if new_d == 0:
                    return False
                if new_d != domains[ci]:
                    domains[ci] = new_d
                    for orid in cell_runs[ci]:
                        if orid != rid and not in_queue[orid]:
                            in_queue[orid] = True
                            stack.append(orid)
        return True

    def search(domains, queue):
        if not propagate(domains, queue):
            return None
        # MRV: unassigned cell with fewest candidates
        target = -1
        target_count = 10
        _bc = int.bit_count
        for ci in range(n):
            d = domains[ci]
            if d & (d - 1) != 0:  # more than one bit
                cnt = _bc(d)
                if cnt < target_count:
                    target = ci
                    target_count = cnt
                    if cnt == 2:
                        break
        if target == -1:
            return domains  # fully assigned
        d = domains[target]
        while d:
            bit = d & -d
            d ^= bit
            child = domains[:]
            child[target] = bit
            result = search(child, cell_runs[target])
            if result is not None:
                return result
        return None

    solved = search([_FULL] * n, list(range(len(runs))))
    if solved is None:
        return None
    out = [row[:] for row in grid]
    for idx, (r, c) in enumerate(cells):
        out[r][c] = str(solved[idx].bit_length())  # single bit d-1 -> digit d
    return out


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = None
    for fn in os.listdir(in_dir):
        if fn.endswith(".in"):
            name = fn
            break
    if name is None:
        return
    with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
        lines = f.read().splitlines()
    pos = 0
    t = int(lines[pos].strip())
    pos += 1
    out_lines = []
    for _ in range(t):
        parts = lines[pos].split()
        pos += 1
        height, width = int(parts[0]), int(parts[1])
        grid = []
        for _ in range(height):
            grid.append(lines[pos].split())
            pos += 1
        solved = solve_grid(grid, height, width)
        if solved is None:
            solved = grid
        for row in solved:
            out_lines.append(" ".join(row))
    os.makedirs(out_dir, exist_ok=True)
    out_id = name[:-3] if name.endswith(".in") else name
    with open(os.path.join(out_dir, out_id + ".out"), "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + "\n")


if __name__ == "__main__":
    main()
