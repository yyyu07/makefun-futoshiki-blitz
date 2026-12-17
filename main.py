import os
import sys

sys.setrecursionlimit(10000)


def solve_one(n, givens, ineqs):
    """Solve one Futoshiki puzzle.

    Domains are bitmasks: bit (v-1) set means value v is still possible.
    Propagation, repeated to a fixed point at every search node:
      * singleton elimination across row/column peers,
      * inequality bound propagation (a < b prunes a to values below
        max(dom(b)) and b to values above min(dom(a)); iterating this
        also propagates bounds along inequality chains),
      * hidden singles in every row and column (computed with the
        once/twice bitmask trick, which also detects a value that has
        no remaining home in a unit),
      * naked pairs and hidden pairs, tried only once the cheaper
        rules above stall.
    Branching picks the non-singleton cell with the fewest candidates
    (MRV), breaking ties toward cells in more inequalities.
    """
    m = n * n
    full = (1 << n) - 1

    rows = [list(range(r * n, r * n + n)) for r in range(n)]
    cols = [[r * n + c for r in range(n)] for c in range(n)]
    units = rows + cols
    row_of = [i // n for i in range(m)]
    col_of = [i % n for i in range(m)]

    # lt_mask[k] = values < k ; gt_mask[k] = values > k  (k in 1..n)
    lt_mask = [0] * (n + 2)
    gt_mask = [0] * (n + 2)
    for k in range(1, n + 2):
        lt_mask[k] = (1 << (k - 1)) - 1
        gt_mask[k] = full & ~((1 << k) - 1)

    degree = [0] * m
    for a, b in ineqs:
        degree[a] += 1
        degree[b] += 1

    dom0 = [full] * m
    for i, v in enumerate(givens):
        if v:
            dom0[i] = 1 << (v - 1)

    def pair_pass(dom):
        """Naked-pair and hidden-pair pruning in every row/column.

        Only run once the cheaper rules above have stalled, so easy
        nodes pay nothing for it. Return (ok, changed).
        """
        changed = False
        for unit in units:
            # Naked pairs: two cells with the identical 2-value domain
            # own those values, so no other cell in the unit may use them.
            seen = {}
            pairs = []
            for i in unit:
                d = dom[i]
                if d.bit_count() == 2:
                    if d in seen:
                        pairs.append((d, seen[d], i))
                    else:
                        seen[d] = i
            for d, a, b in pairs:
                for i in unit:
                    if i != a and i != b and dom[i] & d:
                        nd = dom[i] & ~d
                        if nd == 0:
                            return False, changed
                        dom[i] = nd
                        changed = True
            # Hidden pairs: two values whose only homes in the unit are
            # the same two cells force those cells to those two values.
            pos = [0] * n  # pos[v-1] = bitmask of unit positions holding v
            for p, i in enumerate(unit):
                d = dom[i]
                while d:
                    bit = d & -d
                    d ^= bit
                    pos[bit.bit_length() - 1] |= 1 << p
            by_pos = {}
            for v in range(n):
                pm = pos[v]
                if pm.bit_count() == 2:
                    if pm in by_pos:
                        allowed = (1 << by_pos[pm]) | (1 << v)
                        for p, i in enumerate(unit):
                            if pm >> p & 1:
                                nd = dom[i] & allowed
                                if nd == 0:
                                    return False, changed
                                if nd != dom[i]:
                                    dom[i] = nd
                                    changed = True
                    else:
                        by_pos[pm] = v
        return True, changed

    def propagate(dom):
        """Prune dom in place to a fixed point. Return False on conflict."""
        while True:
            # Cheap rules to a fixed point first.
            while True:
                changed = False

                # --- singleton elimination (row/col peers) ---
                row_single = [0] * n
                col_single = [0] * n
                for i in range(m):
                    d = dom[i]
                    if d == 0:
                        return False
                    if d & (d - 1) == 0:  # singleton
                        r = row_of[i]
                        c = col_of[i]
                        if (row_single[r] | col_single[c]) & d:
                            return False  # duplicate singleton in a unit
                        row_single[r] |= d
                        col_single[c] |= d
                for i in range(m):
                    d = dom[i]
                    if d & (d - 1):
                        nd = d & ~(row_single[row_of[i]] | col_single[col_of[i]])
                        if nd == 0:
                            return False
                        if nd != d:
                            dom[i] = nd
                            changed = True

                # --- inequality bound propagation ---
                for a, b in ineqs:
                    da = dom[a]
                    db = dom[b]
                    # a < b: a must be < max(db); b must be > min(da)
                    na = da & lt_mask[db.bit_length()]
                    if na == 0:
                        return False
                    if na != da:
                        dom[a] = na
                        da = na
                        changed = True
                    nb = db & gt_mask[(da & -da).bit_length()]
                    if nb == 0:
                        return False
                    if nb != db:
                        dom[b] = nb
                        changed = True

                # --- hidden singles in rows/columns ---
                for unit in units:
                    once = 0
                    twice = 0
                    for i in unit:
                        d = dom[i]
                        twice |= once & d
                        once |= d
                    if once != full:
                        return False  # some value has no home in this unit
                    hs = once & ~twice  # values occurring in exactly one cell
                    while hs:
                        bit = hs & -hs
                        hs ^= bit
                        for i in unit:
                            if dom[i] & bit:
                                if dom[i] != bit:
                                    dom[i] = bit
                                    changed = True
                                break

                if not changed:
                    break
            # Basic rules stalled: try pair reasoning, then loop back
            # to the cheap rules if it pruned anything.
            ok, changed = pair_pass(dom)
            if not ok:
                return False
            if not changed:
                return True

    def search(dom):
        if not propagate(dom):
            return None
        # MRV branching cell
        best = -1
        best_cnt = n + 1
        best_deg = -1
        for i in range(m):
            d = dom[i]
            if d & (d - 1):
                cnt = d.bit_count()
                if cnt < best_cnt or (cnt == best_cnt and degree[i] > best_deg):
                    best = i
                    best_cnt = cnt
                    best_deg = degree[i]
                    if cnt == 2 and degree[i] >= 4:
                        pass  # keep scanning: a later 2 may have more degree
        if best < 0:
            return dom  # every cell singleton and consistent: solved
        d = dom[best]
        while d:
            bit = d & -d
            d ^= bit
            child = dom[:]
            child[best] = bit
            res = search(child)
            if res is not None:
                return res
        return None

    sol = search(dom0)
    if sol is None:
        # Spec guarantees a unique solution; fall back to givens if not.
        return [givens[i * n:(i + 1) * n] for i in range(n)]
    return [[sol[r * n + c].bit_length() for c in range(n)] for r in range(n)]


def solve_text(text):
    data = list(map(int, text.split()))
    if not data:
        return ""
    pos = 0
    t = data[pos]
    pos += 1
    out_lines = []
    for _ in range(t):
        n = data[pos]
        k = data[pos + 1]
        pos += 2
        givens = data[pos:pos + n * n]
        pos += n * n
        ineqs = []
        for _ in range(k):
            r1, c1, r2, c2 = data[pos:pos + 4]
            pos += 4
            ineqs.append((r1 * n + c1, r2 * n + c2))
        grid = solve_one(n, givens, ineqs)
        for row in grid:
            out_lines.append(" ".join(map(str, row)))
    return "\n".join(out_lines) + ("\n" if out_lines else "")


def main():
    in_dir = "/input"
    names = []
    if os.path.isdir(in_dir):
        names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    if names:
        os.makedirs("/output", exist_ok=True)
        for name in names:
            with open(os.path.join(in_dir, name), "r") as fh:
                text = fh.read()
            stem = name[:-3]
            with open(os.path.join("/output", stem + ".out"), "w") as fh:
                fh.write(solve_text(text))
    else:
        # Local sample testing: stdin -> stdout.
        sys.stdout.write(solve_text(sys.stdin.read()))


if __name__ == "__main__":
    main()
