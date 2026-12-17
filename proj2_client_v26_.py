#!/usr/bin/env python3
"""Proj2 student skeleton: one program, one student account.

    python -m pip install requests
    python proj2_client.py --student-id YOUR_STUDENT_ID
    python proj2_client.py --student-id YOUR_STUDENT_ID --week 2

Week 1 is the default. Week 2 opens on 23 October 2026, 00:00 KST.
To test both networks, run the same file in two terminals, one per week.

Edit only the Algorithm class. Each teammate runs their own copy on their own
computer, and teammates may use different algorithms. All teammates must keep
running their programs until the 1,000-round attempt finishes.

For each round, the client calls choose_bid(observation), submits your bid,
waits for all teammates, then calls on_result(result) with your feedback.
The same Algorithm object is reused: store values on self to remember them
between rounds. Login, requests, waiting and retries are handled for you.
"""
import argparse
import math
import time

import requests


# ---------- Your work: edit the methods in this class ----------
class _Steady:
    P = 0.22
    ETA = 0.005
    TEAM_TOTAL = 100000.0
    START_TOTAL = 97.0
    STREAK = 25
    FAST = 0.02
    MEMORY = 300
    MIN_EXACT = 15
    EXTRA = 1.5
    GRID = 0.25
    SPAN = 0.2

    def __init__(self):
        self.window = None
        self.share = 0.2
        self.streak = 0
        self.shares = []

    def choose_bid(self, observation: dict) -> int:
        remaining = observation["player"]["remaining"]
        if self.window is None:
            self.share = max(0.02, remaining / self.TEAM_TOTAL)
            self.window = self.START_TOTAL * self.share
        return min(remaining, max(1, int(self.window + 0.5)))

    def on_result(self, result: dict) -> None:
        bid = result["bid"]
        if bid <= 0 or self.window is None:
            return
        share = (result["delivered"] + 0.5, True) if result["lost"] > 0 else (float(bid), False)
        self.shares = (self.shares + [share])[-self.MEMORY:]
        if result["lost"] > 0:
            self.streak = 0
            self.window = max(1.0, self.window * (1 - self.ETA * (1 - self.P)))
        else:
            self.streak += 1
            if self.streak > self.STREAK:
                self.window *= 1 + self.FAST
            else:
                self.window *= 1 + self.ETA * self.P
        if self.streak <= self.STREAK and sum(1 for _, e in self.shares if e) >= self.MIN_EXACT:
            self.window = self._best_rate()

    def _best_rate(self):
        exact = sorted({x for x, e in self.shares if e})
        surv, dist = 1.0, []
        for x in exact:
            at_risk = sum(1 for v, _ in self.shares if v >= x)
            dies = sum(1 for v, e in self.shares if e and v == x)
            if at_risk:
                p = surv * dies / at_risk
                dist.append((x, p))
                surv -= p
        top = max(v for v, _ in self.shares)
        dist.append((top + 1.0, max(0.0, surv)))
        best, best_value = self.window, None
        rate, high = (1 - self.SPAN) * self.window, min((1 + self.SPAN) * self.window, top)
        while rate <= high:
            bid = int(rate + 0.5)
            value = sum(p * (bid if s >= bid else s - 1.5 * (bid - s) - self.EXTRA) for s, p in dist)
            if best_value is None or value > best_value:
                best, best_value = rate, value
            rate += self.GRID
        return best


class Algorithm:
    MAX_AGE = 12
    TRIGGER = 0.5
    MILD_SHARE = 0.7
    SURE = 0.95
    LOW_MEMORY = 300
    RAMP = 1.25
    ADD = 0.75
    DEC = 2.0
    EWMA = 0.1
    SHADES = (0.7, 0.85)
    REFIT = 25
    EM_ITERS = 2
    FLOOR = 0.08
    LEVEL_START = 178.0
    PRIOR_TOP = 8
    PRIOR_PERIODS = 12.0
    DOWN_PRIOR = (0.0056, 0.0056, 0.0056, 0.0056, 0.0056, 0.0056, 0.0056, 0.0225, 0.0281, 0.0337, 0.0393, 0.0449, 0.0449, 0.0506, 0.0506, 0.0618, 0.0618, 0.0674, 0.0674, 0.073, 0.0787, 0.0787, 0.0843, 0.0899, 0.0899, 0.0955, 0.1011, 0.1011, 0.1067, 0.1124, 0.118, 0.118, 0.1236, 0.1236, 0.1292, 0.1348, 0.1404, 0.1404, 0.1517, 0.1517, 0.1573, 0.1629, 0.1685, 0.1854, 0.2079, 0.2135, 0.236, 0.2584)
    MIN_WIDTH = 3
    UP_MEMORY = 150
    UP_MIN = 8
    FINE = (0.9, 0.93, 0.96, 0.98)
    MIN_LO = 3
    SPLIT_GAIN = 3.0
    OVERSHOOT = 0.4
    DOWN_GAP = 6.0
    DOWN_MIN = 5
    PRIOR_LO = 3
    FORCE_AFTER = 4
    REVEAL_SL = 0.15

    def __init__(self):
        self.base = _Steady()
        self.regime = False
        self.belief = {(True, 1): 1.0}
        self.prior = None
        self.low = []
        self.level = 1.0
        self.level_known = False
        self.clean_full = 0.7
        self.full_net = 0.95
        self.state = True
        self.last_seen = 0
        self.obs = []
        self.hz = None
        self.full_now = 1
        self.up = []
        self.table = {}

    def _hazard(self, high, age):
        if self.hz is not None:
            return self.hz[(high, min(age, self.MAX_AGE))]
        return self._prior_hazard(age)

    def _prior_hazard(self, age):
        if age < self.PRIOR_LO:
            return 0.01
        return min(0.99, 1.0 / max(1.0, self.PRIOR_TOP + 1 - age))

    def _refit(self):
        obs = self.obs
        if len(obs) < 2:
            return
        states = [(h, a) for h in (True, False) for a in range(1, self.MAX_AGE + 1)]
        for _ in range(self.EM_ITERS):
            haz = {s: self._hazard(*s) for s in states}
            def step(dist):
                out = dict.fromkeys(states, 0.0)
                for (h, a), p in dist.items():
                    if p:
                        out[(h, min(a + 1, self.MAX_AGE))] += p * (1 - haz[(h, a)])
                        out[(not h, 1)] += p * haz[(h, a)]
                return out
            alphas = []
            alpha = dict.fromkeys(states, 0.0)
            alpha[(False, 1)] = 1.0
            for t, (lu, ld) in enumerate(obs):
                if t:
                    alpha = step(alpha)
                alpha = {s: p * (lu if s[0] else ld) for s, p in alpha.items()}
                z = sum(alpha.values()) or 1.0
                alpha = {s: p / z for s, p in alpha.items()}
                alphas.append(alpha)
            beta = dict.fromkeys(states, 1.0)
            ends = dict.fromkeys(states, 0.0)
            for t in range(len(obs) - 2, -1, -1):
                lu, ld = obs[t + 1]
                nxt = {s: beta[s] * (lu if s[0] else ld) for s in states}
                a_t = alphas[t]
                end_w = {s: a_t[s] * haz[s] * nxt[(not s[0], 1)] for s in states}
                stay_w = {s: a_t[s] * (1 - haz[s]) * nxt[(s[0], min(s[1] + 1, self.MAX_AGE))] for s in states}
                z = sum(end_w.values()) + sum(stay_w.values()) or 1.0
                for s in states:
                    ends[s] += end_w[s] / z
                beta = {s: haz[s] * nxt[(not s[0], 1)] + (1 - haz[s]) * nxt[(s[0], min(s[1] + 1, self.MAX_AGE))] for s in states}
                zb = max(beta.values()) or 1.0
                beta = {s: v / zb for s, v in beta.items()}
            self.hz = {}
            for high in (True, False):
                self.hz.update(self._uniform_hazard(high, ends))

    def _fit_range(self, counts):
        top = self.MAX_AGE
        best, best_ll = (1, top), None
        for lo in range(self.MIN_LO, top + 1):
            for hi in range(lo + self.MIN_WIDTH - 1, top + 1):
                p_in = (1 - self.FLOOR) / (hi - lo + 1)
                ll = sum(c * math.log((p_in if lo <= a <= hi else 0.0) + self.FLOOR / top)
                         for a, c in enumerate(counts, 1) if c > 0)
                if best_ll is None or ll > best_ll:
                    best, best_ll = (lo, hi), ll
        return best, best_ll

    def _uniform_hazard(self, high, ends):
        top = self.MAX_AGE
        up = [ends[(True, a)] for a in range(1, top + 1)]
        down = [ends[(False, a)] for a in range(1, top + 1)]
        pooled = [u + d for u, d in zip(up, down)]
        total = sum(pooled)
        split = False
        own = up if high else down
        _, ll_pool = self._fit_range(pooled)
        (_, ll_up), (_, ll_down) = self._fit_range(up), self._fit_range(down)
        if ll_up + ll_down - ll_pool > self.SPLIT_GAIN * math.log(max(total, 2.0)):
            split = True
        seen = own if split else pooled
        counts = [c + (self.PRIOR_PERIODS / (self.PRIOR_TOP - self.PRIOR_LO + 1) if self.PRIOR_LO <= a <= self.PRIOR_TOP else 0.0)
                  for a, c in enumerate(seen, 1)]
        pmf = self._averaged_pmf(counts)
        out, tail = {}, sum(pmf)
        for a in range(1, top + 1):
            out[(high, a)] = min(0.99, max(0.01, pmf[a - 1] / tail)) if tail > 0 else 0.5
            tail -= pmf[a - 1]
        return out

    def _averaged_pmf(self, counts):
        top = self.MAX_AGE
        fits = []
        for lo in range(self.MIN_LO, top + 1):
            for hi in range(lo + self.MIN_WIDTH - 1, top + 1):
                p_in = (1 - self.FLOOR) / (hi - lo + 1)
                ll = sum(c * math.log((p_in if lo <= a <= hi else 0.0) + self.FLOOR / top)
                         for a, c in enumerate(counts, 1) if c > 0)
                fits.append((lo, hi, p_in, ll))
        peak = max(f[3] for f in fits)
        pmf = [0.0] * top
        for lo, hi, p_in, ll in fits:
            w = math.exp(ll - peak)
            for a in range(1, top + 1):
                pmf[a - 1] += w * ((p_in if lo <= a <= hi else 0.0) + self.FLOOR / top)
        z = sum(pmf)
        return [p / z for p in pmf]

    def _up_dist(self):
        if sum(1 for _, e in self.up if e) < self.UP_MIN:
            return None
        exact = sorted({x for x, e in self.up if e})
        surv, dist = 1.0, []
        for x in exact:
            at_risk = sum(1 for v, _ in self.up if v >= x)
            dies = sum(1 for v, e in self.up if e and v == x)
            if at_risk:
                p = surv * dies / at_risk
                dist.append((x, p))
                surv -= p
        dist.append((float("inf"), max(0.0, surv)))
        return dist

    def _is_up(self, share, bid):
        if share >= self.MILD_SHARE * self.full_now:
            return True
        down = sorted(x for x, exact in self.low if exact)
        return (len(down) >= self.DOWN_MIN and share >= self.OVERSHOOT * bid
                and share > self.DOWN_GAP * down[len(down) // 2])

    def _predict(self, belief):
        out = {}
        for (high, age), p in belief.items():
            h = self._hazard(high, age)
            key = (high, min(age + 1, self.MAX_AGE))
            out[key] = out.get(key, 0.0) + p * (1 - h)
            out[(not high, 1)] = out.get((not high, 1), 0.0) + p * h
        return out

    def _low_dist(self):
        samples = list(self.low) or [(0.5, True)]
        samples += [(self.level * f, True) for f in self.DOWN_PRIOR]
        exact = sorted({x for x, e in samples if e})
        surv, dist = 1.0, []
        for x in exact:
            at_risk = sum(1 for v, e in samples if v >= x)
            dies = sum(1 for v, e in samples if e and v == x)
            if at_risk:
                p = surv * dies / at_risk
                dist.append((x, p))
                surv -= p
        dist.append((float("inf"), max(0.0, surv)))
        return dist

    @staticmethod
    def _low_stats(dist, b):
        gain = clean = 0.0
        for x, p in dist:
            if x >= b:
                gain += p * b
                clean += p
            else:
                gain += p * (x - 1.5 * (b - x))
        return gain, clean

    def _candidates(self):
        top = max(1, int(self.level * 0.3))
        cands = set(range(0, top + 1)) | {self.full_now}
        cands |= {max(1, int(self.full_now * f)) for f in self.SHADES}
        if self._up_dist():
            cands |= {max(1, int(self.full_now * f)) for f in self.FINE}
        return sorted(cands)

    def _value_table(self, dist):
        table = {}
        up = self._up_dist()
        for b in self._candidates():
            if up and b >= 0.8 * self.full_now:
                eh, sh = self._low_stats(up, b)
                eh -= self.base.EXTRA * (1 - sh)
            elif b >= self.full_now:
                eh, sh = self.full_net * b, self.clean_full
            else:
                eh, sh = b, 1.0
            el, sl = self._low_stats(dist, b)
            table[b] = (eh, sh, el, sl)
        return table

    @staticmethod
    def _p_up(belief):
        return sum(p for (high, _), p in belief.items() if high)

    def _myopic(self, belief, table):
        ph = self._p_up(belief)
        return max(ph * eh + (1 - ph) * el for eh, sh, el, sl in table.values())

    def _q(self, belief, b, table):
        eh, sh, el, sl = table[b]
        ph = self._p_up(belief)
        value = ph * eh + (1 - ph) * el
        for high, pr in ((True, ph * (1 - sh)), (False, (1 - ph) * (1 - sl))):
            if pr > 1e-9:
                value += pr * self._myopic(self._predict(self._restrict(belief, high)), table)
        pc = ph * sh + (1 - ph) * sl
        if pc > 1e-9:
            post = self._normalise({k: p * (sh if k[0] else sl) for k, p in belief.items()})
            if post:
                value += pc * self._myopic(self._predict(post), table)
        return value

    @staticmethod
    def _normalise(belief):
        z = sum(belief.values())
        return {k: p / z for k, p in belief.items() if p > 0} if z > 0 else None

    def _restrict(self, belief, high):
        return self._normalise({k: p for k, p in belief.items() if k[0] == high}) or {(high, 1): 1.0}

    def choose_bid(self, observation: dict) -> int:
        base_bid = self.base.choose_bid(observation)
        if not self.regime:
            return base_bid
        self.full_now = max(1, int(self.level))
        self.prior = self._predict(self.belief)
        dist = self._low_dist()
        remaining = observation["player"]["remaining"]
        table = self.table = {b: v for b, v in self._value_table(dist).items()
                              if b <= remaining}
        if remaining not in table and remaining < self.full_now:
            up = self._up_dist()
            eh, sh = self._low_stats(up, remaining) if up else (float(remaining), 1.0)
            if up:
                eh -= self.base.EXTRA * (1 - sh)
            el, sl = self._low_stats(dist, remaining)
            table[remaining] = (eh, sh, el, sl)
        rounds_left = observation.get("total_rounds", 1000) - observation["round"] + 1
        if rounds_left <= 1:
            ph = self._p_up(self.prior)
            bid = max(table, key=lambda b: ph * table[b][0] + (1 - ph) * table[b][2])
        else:
            bid = max(table, key=lambda b: self._q(self.prior, b, table))
        if rounds_left > 1 and observation["round"] - self.last_seen > self.FORCE_AFTER:
            reveal = next((b for b in sorted(table) if b > 0 and table[b][3] <= self.REVEAL_SL), self.full_now)
            bid = max(bid, min(reveal, self.full_now))
        return min(bid, remaining)

    def on_result(self, result: dict) -> None:
        bid, delivered, lost = result["bid"], result["delivered"], result["lost"]
        rnd = result["round"]
        share = delivered + 0.5
        if not self.regime:
            if lost and bid > 0 and share < self.TRIGGER * bid:
                self.regime = True
                self.level = max(1.0, self.LEVEL_START * self.base.share)
                self.level_known = True
                self.state, self.last_seen = False, rnd
                self.belief = {(False, 1): 1.0}
                self.low.append((share, True))
                self.obs.append((0.0, 1.0))
                return
            self.base.on_result(result)
            return
        belief = self.prior or self.belief
        full = bid >= self.full_now
        near_full = bid >= min(self.SHADES) * self.full_now
        sl_clean = 1.0
        if bid <= 0:
            post = belief
            self.obs.append((1.0, 1.0))
        elif lost:
            high = self._is_up(share, bid)
            post = self._restrict(belief, high)
            self.obs.append((1.0, 0.0) if high else (0.0, 1.0))
            if high and near_full:
                self.up = (self.up + [(share, True)])[-self.UP_MEMORY:]
                self.clean_full += self.EWMA * (0 - self.clean_full)
                self.full_net += self.EWMA * ((delivered - result["penalty"]) / bid - self.full_net)
                if not self.level_known or share < self.MILD_SHARE * self.full_now:
                    self.level = max(1.0, share)
                    self.level_known = share >= self.MILD_SHARE * self.full_now
                else:
                    self.level = max(1.0, self.level - self.DEC * self.base.share)
            elif not high:
                self.low = (self.low + [(share, True)])[-self.LOW_MEMORY:]
        else:
            _, sl = self._low_stats(self._low_dist(), bid)
            sl_clean = sl
            sh = self.table[bid][1] if bid in self.table else (self.clean_full if full else 1.0)
            post = self._normalise({k: p * (sh if k[0] else sl) for k, p in belief.items()}) or {(True, 1): 1.0}
            self.obs.append((sh, max(sl, 1e-3)))
            if near_full and self._p_up(post) > self.SURE:
                self.up = (self.up + [(float(bid), False)])[-self.UP_MEMORY:]
            if near_full:
                self.clean_full += self.EWMA * (1 - self.clean_full)
                self.full_net += self.EWMA * (1 - self.full_net)
            if near_full and self._p_up(post) > self.SURE:
                if self.level_known:
                    self.level += self.ADD * self.base.share
                elif full:
                    self.level *= self.RAMP
            if 1 - self._p_up(post) > self.SURE:
                self.low = (self.low + [(float(bid), False)])[-self.LOW_MEMORY:]
        self.belief = post
        if len(self.obs) % self.REFIT == 0:
            self._refit()
        if lost:
            revealed = self._is_up(share, bid)
        elif full or (bid > 0 and sl_clean <= self.REVEAL_SL):
            revealed = True
        else:
            revealed = None
        if bid > 0 and revealed is not None:
            self.state = revealed
            self.last_seen = rnd


# ---------- HTTP client: leave the code below unchanged ----------
# You can implement your controller using only the class above.
# This section logs in, submits one bid per round and retrieves your feedback.
# When remaining reaches 0, it skips choose_bid() and submits 0 automatically;
# keep the program running so your team can complete all 1,000 rounds.
def run(base, student_id, password, poll_seconds=0.1, week=1):
    url = base.rstrip("/")
    if not url.endswith("/proj2"):
        url += "/proj2"
    with requests.Session() as http:
        def request(method, path, **kwargs):
            # Select the week on every request; two programs can use the same ID.
            kwargs["params"] = {**kwargs.get("params", {}), "week": week}
            # If a response is lost, retry the exact same request safely.
            while True:
                try:
                    response = http.request(method, url + path, timeout=(3, 10), **kwargs)
                    if response.status_code >= 500:
                        response.raise_for_status()
                    if not response.ok:
                        raise RuntimeError(response.json().get("error", "Request failed."))
                    return response.json()
                except (requests.Timeout, requests.ConnectionError, requests.HTTPError):
                    print(f"[{student_id}] Connection interrupted; retrying.")
                    time.sleep(1)

        request("POST", "/login", json={"student_id": student_id, "password": password})
        state = request("GET", "/api/me")
        if not state["player"]:
            raise RuntimeError("Your student ID has not been assigned to a team.")
        run_id = request("POST", "/api/ready", json={"run_id": state["run_id"]})["run_id"]
        algorithm, seen_round = Algorithm(), 0
        print(f"[{student_id}] Week {week} connected. Waiting for every teammate's own program.")

        def feedback(result):
            nonlocal seen_round
            # Polling/retries can return the same result; process it only once.
            if result["round"] <= seen_round:
                return
            algorithm.on_result(result)
            seen_round = result["round"]
            print(f"[{student_id}] R{seen_round:04d} bid={result['bid']} delivered={result['delivered']} "
                  f"lost={result['lost']} penalty={result['penalty']} left={result['after']}")

        while True:
            state = request("GET", "/api/me", params={"after_round": seen_round})
            if state["run_id"] != run_id:
                raise RuntimeError("Your team prepared another attempt. Restart your program to join it.")
            for result in state["player"]["history"]:
                # Also recover any missed feedback when joining an active run.
                feedback(result)
            if state["phase"] == "aborted":
                raise RuntimeError(state["abort_reason"] + " Restart all teammates' programs to retry.")
            if state["phase"] == "finished":
                print(f"[{student_id}] Week {week} completed. Team standing:", state.get("standing"))
                return state["grade"]
            player = state["player"]
            amount = player["bid"]  # Resume a request already accepted by the server.
            if amount is None:
                amount = 0 if player["remaining"] == 0 else algorithm.choose_bid(state)
            if type(amount) is not int or not 0 <= amount <= player["remaining"]:
                raise ValueError("choose_bid must return an integer from 0 to your remaining data.")
            receipt = request("POST", "/api/bid", json={"run_id": run_id, "round": state["round"], "bid": amount})
            while receipt["status"] == "waiting":
                # Your bid is accepted; wait until every teammate has submitted.
                time.sleep(poll_seconds)
                receipt = request("GET", "/api/result", params={"run_id": run_id, "round": state["round"]})
            feedback(receipt["result"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--student-id", required=True, help="Your own student ID.")
    parser.add_argument("--base-url", default="http://www.toysugang.korea.ac.kr")
    parser.add_argument("--week", type=int, choices=[1, 2], default=1, help="Network to use (default: 1).")
    args = parser.parse_args()
    try:
        run(args.base_url, args.student_id, "1111", week=args.week)
    except KeyboardInterrupt:
        print("Client stopped. Missing requests for 60 seconds will stop your team's attempt.")
    except (RuntimeError, ValueError, requests.RequestException) as exc:
        parser.exit(1, str(exc) + "\n")


if __name__ == "__main__":
    main()
