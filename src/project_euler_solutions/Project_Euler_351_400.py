#!/usr/bin/env python

from typing import (
    Dict,
    List,
    Tuple,
    Set,
    Union,
    Generator,
    Callable,
    Optional,
    Any,
    Hashable,
    Iterable,
)

import bisect
import functools
import heapq
import itertools
import math
import numpy as np
import os
import random
import sys
import time
import scipy.optimize as sp_opt

from collections import deque, defaultdict
from sortedcontainers import SortedDict, SortedList, SortedSet
from gmpy2 import mpfr

from data_structures.fractions import CustomFraction
from data_structures.prime_sieves import PrimeSPFsieve, SimplePrimeSieve
from data_structures.fenwick_tree import FenwickTree


from algorithms.number_theory_algorithms import gcd, lcm, isqrt, integerNthRoot, solveLinearCongruence, extendedEuclideanAlgorithm, solveLinearNonHomogeneousDiophantineEquation, floorHarmonicSeries
from algorithms.pseudorandom_number_generators import blumBlumShubPseudoRandomGenerator
from algorithms.continued_fractions_and_Pell_equations import pellSolutionGenerator, generalisedPellSolutionGenerator, pellFundamentalSolution
from algorithms.Pythagorean_triple_generators import pythagoreanTripleGeneratorByHypotenuse
from algorithms.string_searching_algorithms import KnuthMorrisPratt, rollingHashWithValue


def calculatePrimeFactorisation(
    num: int,
    ps: Optional[PrimeSPFsieve]=None,
) -> Dict[int, int]:
    """
    For a strictly positive integer, calculates its prime
    factorisation.

    This is performed using direct division.

    Args:
        Required positional:
        num (int): The strictly positive integer whose prime
                factorisation is to be calculated.

        Optional named:
        ps (PrimeSPFsieve object or None): If given, a smallest
                prime factor prime sieve object used to calculate
                the prime factorisation. If given as None, the
                factorisation is performed through direct division.
    
    Returns:
    Dictionary (dict) giving the prime factorisation of num, whose
    keys are strictly positive integers (int) giving the prime
    numbers that appear in the prime factorisation of num, with the
    corresponding value being a strictly positive integer (int)
    giving the number of times that prime appears in the
    factorisation (i.e. the power of that prime in the prime
    factorisation of the factor num). An empty dictionary is
    returned if and only if num is the multiplicative identity
    (i.e. 1).
    """
    if ps is not None:
        return ps.primeFactorisation(num)
    exp = 0
    while not num & 1:
        num >>= 1
        exp += 1
    res = {2: exp} if exp else {}
    for p in range(3, num, 2):
        if p ** 2 > num: break
        exp = 0
        while not num % p:
            num //= p
            exp += 1
        if exp: res[p] = exp
    if num > 1:
        res[num] = 1
    return res

# Problem 351
def eulerTotientSum(m: int, ps: Optional[PrimeSPFsieve]=None) -> int:
    # Using the identity:
    # phi_cumu(n) = n * (n + 1) / 2 - sum(d = 2 to n) phi_cumu(floor(n / d))
    m_twothirds_floor = integerNthRoot(m * m, 3)
    phi = [0, 1]
    phi_cumu = [0, 1]
    for num in range(2, m_twothirds_floor + 1):
        pf = calculatePrimeFactorisation(num, ps=ps)
        totient = 1
        for p, f in pf.items():
            totient *= (p - 1) * p ** (f - 1)
        phi.append(totient)
        phi_cumu.append(phi_cumu[-1] + phi[-1])
    memo = {}
    def recur(num: int) -> int:
        if num <= m_twothirds_floor:
            return phi_cumu[num]
        elif num in memo.keys():
            return memo[num]
        res = (num * (num + 1)) >> 1
        i = 2
        while i < num:
            q = num // i
            r = num // q
            i2 = min(r, num)
            res -= (i2 - i + 1) * recur(q)
            i = i2 + 1
        memo[num] = res
        return res
    res = recur(m)
    #print(memo)
    return res

def hiddenPointsInTriangularLatticeHexagon(
    hexagon_side_length: int=10 ** 8,
    ps: Optional[PrimeSPFsieve]=None,
) -> int:
    """
    Solution to Project Euler #351
    """
    n = hexagon_side_length
    res = 3 * (n) * (n + 1)
    if ps is not None: ps.extendSieve(n)
    #print("hello", res)
    #for num in range(1, n + 1):
    #    #pf = calculatePrimeFactorisation(num, ps=ps)
    #    #totient = 1
    #    #for p, f in pf.items():
    #    #    totient *= (p - 1) * p ** (f - 1)
    #    res -= 6 * totient
    #    #print(num, res)
    ets = eulerTotientSum(n, ps=ps)
    #print(n, ets)
    return res - 6 * ets

# Problem 352
def bloodTestOptimalStrategyMeanTestCountTopDown(n_subjects: int, p_infected: int) -> float:

    memo = {}
    def recur(n_subjects: int, known_contains_infected: bool) -> float:
        if not n_subjects: return 0.
        if n_subjects == 1:
            return float(not known_contains_infected)
        args = (n_subjects, known_contains_infected)
        if args in memo.keys():
            return memo[args]
        #p2 = p_infected / (1 - (1 - p_infected) ** n_subjects) if known_contains_infected else p_infected
        res = float("inf")
        for n_select in range(1, n_subjects + (not known_contains_infected)):
            p_pos = (1 - (1 - p_infected) ** n_select) / (1 - (1 - p_infected) ** n_subjects) if known_contains_infected else 1 - (1 - p_infected) ** n_select
            ans = 1 + p_pos * (recur(n_select, True) + recur(n_subjects - n_select, False)) + (1 - p_pos) * recur(n_subjects - n_select, known_contains_infected)
            res = min(res, ans)
        memo[args] = res
        return res
    
    res = recur(n_subjects, False)
    #print(memo)
    return res

def bloodTestOptimalStrategyMeanTestCountBottomUp(
    n_subjects: int,
    p_infected: int,
) -> float:
    # TODO- write version of this using fractions rather than floats
    dp = [[float("inf"), float("inf")] for _ in range(n_subjects + 1)]
    
    dp[0] = [0., 0.]
    if n_subjects >= 1:
        dp[1] = [1., 0.]

    for num in range(2, n_subjects + 1):
        #print(num)
        #dp.append([float("inf"), float("inf")])
        for n_select in range(1, num):
            #print(f"n_select = {n_select}")
            p_pos = (1 - (1 - p_infected) ** n_select) / (1 - (1 - p_infected) ** num)
            #print(p_pos)
            #print((dp[n_select][1] + dp[num - n_select][0]), (1 - p_pos) * dp[num - n_select][1])
            dp[num][1] = min(dp[num][1], 1 + p_pos * (dp[n_select][1] + dp[num - n_select][0]) + (1 - p_pos) * dp[num - n_select][1])
        for n_select in range(1, num + 1):
            p_pos = 1 - (1 - p_infected) ** n_select
            dp[num][0] = min(dp[num][0], 1 + p_pos * (dp[n_select][1] + dp[num - n_select][0]) + (1 - p_pos) * dp[num - n_select][0])
    #print(dp)
    return dp[n_subjects][0]

def bloodTestOptimalStrategyMeanTestCountSum(
    n_subjects: int=10 ** 4,
    p_infected_vals: Iterable[int]=(.01 * x for x in range(1, 51)),
) -> float:
    """
    Solution to Project Euler #352
    """
    res = 0.
    for p in p_infected_vals:
        ans = bloodTestOptimalStrategyMeanTestCountBottomUp(n_subjects, p)
        print(n_subjects, p, ans)
        res += ans
    return res

# Problem 353
def calculateMoonPathMinimumRisk(r: int) -> float:
    r_sq = r * r
    r_dbl_sq = r_sq << 2

    def arcNormalisedDistance(start: tuple[int, int, int], end: tuple[int, int, int]) -> float:
        # Note this assumes that start and end are both exactly
        # r away from the origin
        #
        dot_prod = sum(x * y for x, y in zip(start, end))
        if abs(dot_prod) > r_sq:
            raise ValueError("The points are too far apart to both be on the surface of the sphere")
        return math.acos(dot_prod / r_sq) / math.pi
        """
        d_sq = sum((x - y) ** 2 for x, y in zip(start, end))
        if d_sq > r_dbl_sq:
            raise ValueError("The points are too far apart to both be on the surface of the sphere")
        return (2 * math.asin(math.sqrt(d_sq / r_dbl_sq)) / math.pi)
        """

    def arcRisk(start: tuple[int, int, int], end: tuple[int, int, int]) -> float:
        # Note this assumes that start and end are both exactly
        # r away from the origin
        arc_dist = arcNormalisedDistance(start, end)
        return arc_dist * arc_dist

    arc_dist_lb = (2 * math.asin(math.sqrt(2 / r_dbl_sq)) / math.pi)
    arc_dist_lb_risk = arc_dist_lb * arc_dist_lb

    def heuristic(pt: tuple[int, int, int]) -> float:
        d = arcNormalisedDistance(pt, (0, 0, -r))
        m = math.ceil(d / arc_dist_lb)
        return m * arc_dist_lb_risk

    pts = [(0, 0, r)]

    sq_lst = [x * x for x in range(r + 1)]

    for z in reversed(range(r)):
        z_sq = z * z
        rem = r_sq - z_sq
        x_max = bisect.bisect_right(sq_lst, rem >> 1) - 1
        for x in range(x_max + 1):
            #print(f"z = {z}, x = {x}")
            y_sq = r_sq - z_sq - x * x
            y = bisect.bisect_right(sq_lst, y_sq) - 1
            if sq_lst[y] != y_sq: continue
            pts.append((x, y, z))
    print(f"number of points = {len(pts)}")
    #heuristics = [heuristic(pt) for pt in pts]
    #heuristics, pts = zip(*sorted(zip(heuristics, pts)))
    #print("pts:", pts)
    #print(heuristics)

    h = [(0., 0)]
    dists = [float("inf") for _ in pts]
    dists[0] = 0.
    remain = set(range(len(pts)))

    # Dijkstra algorithm
    while h:
        d0, idx0 = heapq.heappop(h)
        if idx0 not in remain: continue
        remain.remove(idx0)
        dists[idx0] = d0
        #d0 = -d0_neg
        pt0 = pts[idx0]
        pt0_lst = list({pt0, (pt0[1], pt0[0], pt0[2]), (-pt0[0], pt0[1], pt0[2])})#, (pt0[1], -pt0[0], pt0[2])})
        for idx in remain:
            d = float("inf")
            pt = pts[idx]
            for pt0 in pt0_lst:
                d = min(d, arcRisk(pt0, pt))
            d += d0
            if d >= dists[idx]: continue
            dists[idx] = d
            heapq.heappush(h, (d, idx))
    #print(pts)
    #print(dists)
    res = float("inf")
    for i1, (pt1, d1) in enumerate(zip(pts, dists)):
        #res = min(res, 2 * d1 + arcRisk(pt1, (pt1[0], pt1[1], -pt1[2])))
        for i2 in range(i1 + 1):
            pt2_0 = pts[i2]
            d2 = dists[i2]
            d = d1 + d2
            if d >= res: continue
            pt2_lst = list({(pt2_0[0], pt2_0[1], -pt2_0[2]), (pt2_0[1], pt2_0[0], -pt2_0[2]), (-pt2_0[0], pt2_0[1], -pt2_0[2])})
            for pt2 in pt2_lst:
                #print(pt1, pt2, d)
                res = min(res, d + arcRisk(pt1, pt2))
    return res
    
    """
    cnt = 1
    #print((0, 0, r))
    dists = SortedList()
    dists_dict = {}
    pt = (0, 0, r)
    dists.add((0., pt))
    #dists_dict[pt] = 0.
    
    for z in reversed(range(r)):
        z_sq = z * z
        rem = r_sq - z_sq
        x_max = bisect.bisect_right(sq_lst, rem >> 1) - 1
        for x in range(x_max + 1):
            #print(f"z = {z}, x = {x}")
            y_sq = r_sq - z_sq - x * x
            y = bisect.bisect_right(sq_lst, y_sq) - 1
            if sq_lst[y] != y_sq: continue
            pt = (x, y, z)
            d = float("inf")
            #print((x, y, z))
            #cnt += 1
            for d0, pt0 in dists:
                if d0 >= d: break
                pt0_lst = [pt0, (pt0[1], pt0[0], pt0[2]), (-pt0[0], pt0[1], pt0[2])]
                for pt0_0 in pt0_lst:
                    d = min(d, d0 + arcRisk(pt0_0, pt))
            dists.add((d, pt))
    #print(dists)
    res = float("inf")
    for i1, (d1, pt1) in enumerate(dists):
        for i2 in range(i1 + 1):
            d2, pt2_0 = dists[i2]
            d = d1 + d2
            if d >= res: continue
            pt2_lst = [(pt2_0[0], pt2_0[1], -pt2_0[2]), (pt2_0[1], pt2_0[0], -pt2_0[2]), (-pt2_0[0], pt2_0[1], -pt2_0[2])]
            for pt2 in pt2_lst:
                res = min(res, d + arcRisk(pt1, pt2))
    return res
    """
    """
    for z in reversed(range(r)):
        z_sq = z * z
        rem = r_sq - z_sq
        for x in range((isqrt(rem >> 1)) + 1):
            #print(f"z = {z}, x = {x}")
            y_sq = r_sq - z_sq - x * x
            y = isqrt(y_sq)
            if y_sq != y * y: continue
            print((x, y, z))
            cnt += 1
    """
    #print(f"total number of integer points = {cnt}")
    #return 0.

def calculateMoonPathMinimumRiskMersenneNumberRadiiSum(mersenne_max: int=15) -> float:
    """
    Solution to Project Euler #353
    """
    res = 0.
    since0 = time.time()
    for n in range(1, mersenne_max + 1):
        since = time.time()
        ans = calculateMoonPathMinimumRisk((1 << n) - 1)
        res += ans
        t = time.time()
        print(n, (1 << n) - 1, ans, res, f"time for this case = {t - since:.4f} seconds, total time so far = {t - since0:.4f} seconds")
    return res

# Problem 354
def honeycombDistanceCount(
    dist_sq: int,
    ps: Optional[PrimeSPFsieve]=None,
) -> int:
    q, r = divmod(dist_sq, 3)
    if r: return 0
    pf = calculatePrimeFactorisation(q, ps=ps)
    res = 1
    for p, f in pf.items():
        r = p % 3
        if not r: continue
        elif r == 2:
            if f & 1: return 0
            continue
        res *= f + 1
    return 6 * res

def distancesWithExactHoneycombNumberCountBruteForce(
    honeycomb_number: int,
    dist_sq_max: int,
    ps: Optional[PrimeSPFsieve]=None,
) -> int:
    if honeycomb_number % 6: return 0
    res = 0
    for dist_sq in range(3, dist_sq_max + 1, 3):
        if honeycombDistanceCount(dist_sq, ps=ps) != honeycomb_number:
            continue
        print(dist_sq)
        res += 1
    return res

def distancesWithExactHoneycombNumberCount(
    honeycomb_number: int,
    dist_sq_max: int,
    ps: Optional[PrimeSPFsieve]=None,
) -> int:
    """
    Solution to Project Euler #354
    """
    num_mx = dist_sq_max // 3
    hn_div_6, r = divmod(honeycomb_number, 6)
    if r: return 0
    if ps is None:
        ps = PrimeSPFsieve()
    hn_div_6_pf = calculatePrimeFactorisation(hn_div_6, ps=ps)
    exp_dict = {x - 1: f for x, f in hn_div_6_pf.items()}
    #n_p = sum(hn_div_6_pf.values())
    #print(exp_dict)
    #exps_lst = []
    it = ps.primeGenerator()
    p_exp_lst = sorted(exp_dict.keys())
    lb = 1
    for i in reversed(range(1, len(p_exp_lst))):
        exp = p_exp_lst[i]
        f = exp_dict[exp]
        remain = f
        for p in it:
            if p % 3 != 1: continue
            lb *= p ** exp
            if remain == 1: break
            remain -= 1
    if len(p_exp_lst):
        exp = p_exp_lst[0]
        f = exp_dict[exp]
        remain = f
        if remain > 1:
            for p in it:
                if p % 3 != 1: continue
                lb *= p ** exp
                if remain == 2: break
                remain -= 1
        lb2 = lb
        for p in it:
            if p % 3 != 1: continue
            lb2 *= p ** exp
            break
    else:
        lb = 1
        lb2 = 1
    if lb2 > num_mx: return 0
    md3_2_p_prod_ub = isqrt(num_mx // lb2)
    
    ps.extendSieve(md3_2_p_prod_ub)
    md3_2_p_prod_lst = [2]
    md3_2_p_prod_sq_lst = [4]
    for num1 in range(4, md3_2_p_prod_ub + 1, 3):
        num2 = num1 + 1
        lst = [num1] if num1 == md3_2_p_prod_ub else [num1, num2]
        for num in lst:
            if num < len(ps.sieve):
                p, _, fact = ps.sieve[num]
            else:
                p = ps.getSmallestPrimeFactor(num)
                fact2 = num // p
                r = 0
                while not r:
                    fact = fact2
                    fact2, r = divmod(fact, p)
            #if num == 33: print(p, num2)
            if p % 3 != 2: continue
            if fact != 1:
                j = bisect.bisect_left(md3_2_p_prod_lst, fact)
                if j >= len(md3_2_p_prod_lst) or md3_2_p_prod_lst[j] != fact:
                    continue
            md3_2_p_prod_lst.append(num)
            md3_2_p_prod_sq_lst.append(num * num)

    #def primeTest(num: int, ps: Optional[SimplePrimeSieve]=None) -> bool:
    #    if ps is not None and p < len(ps.sieve):
    #        return ps.sieve[num] if isinstance(ps.sieve[num], bool) else (ps.sieve[num][0] == num)
    #    else:
    #        ps = SimplePrimeSieve()
    #    return ps.millerRabinPrimalityTestWithKnownBounds(num, max_n_additional_trials_if_above_max=10)[0]

    def primeTest(num: int) -> bool:
        return ps.isPrime(
            num,
            extend_sieve=False,
            extend_sieve_sqrt=False,
            use_miller_rabin_screening=True,
            n_miller_rabin_trials=10,
        )

    md3_1_p_ub = integerNthRoot(num_mx // lb, exp) if p_exp_lst else 1
    md3_1_p_lst = []
    for p in range(4, md3_1_p_ub + 1, 3):
        if primeTest(p): md3_1_p_lst.append(p)

    #print(lb, lb2, md3_1_p_ub, isqrt(md3_2_p_prod_ub))
    #print(f"lb2 = {lb2}, md3_2_p_prod_ub = {md3_2_p_prod_ub}, num_mx = {num_mx}")
    #print(md3_2_p_prod_lst)
    #print(md3_2_p_prod_sq_lst)
    #print(len(md3_2_p_prod_lst))
    #print(len(md3_1_p_lst))
    #print(md3_1_p_lst)

    def integersWithGivenPrimeFactorsAndPrimeExponentsGenerator(
        p_exp_dict: dict[int, int],
        p_lst: list[int],
        num_max: Optional[int]=None,
    ) -> Generator[int, None, None]:
        if not p_exp_dict:
            yield 1
            return
        p_exp_lst = sorted(p_exp_dict.keys())
        p_idx_seen = set()#SortedList(range(len(p_lst)))
        #print(p_exp_dict)
        #print(p_exp_lst)

        p_fact_curr = {}

        def recur(curr: int, remain: Union[int, float], exp_idx: int, p_remain: int, p_idx_mn: int=0) -> Generator[int, None, None]:
            #print(curr, remain, exp_idx, p_remain, p_idx_mn, p_idx_seen)
            if not p_remain:
                if not exp_idx:
                    #print(p_fact_curr)
                    yield curr
                    return
                exp_idx -= 1
                exp = p_exp_lst[exp_idx]
                p_remain = p_exp_dict[exp] - 1
                p_idx_mn = 0
            else:
                p_remain -= 1
                exp = p_exp_lst[exp_idx]
            for p_idx in range(p_idx_mn, len(p_lst)):
                if p_idx in p_idx_seen: continue
                p = p_lst[p_idx]
                p_pow = p ** exp
                if p_pow > remain: break
                p_fact_curr[p] = exp
                sol_seen = False
                p_idx_seen.add(p_idx)
                for num in recur(curr * p_pow, remain // p_pow, exp_idx, p_remain, p_idx_mn=p_idx + 1): 
                    yield num
                    sol_seen = True
                p_idx_seen.remove(p_idx)
                p_fact_curr.pop(p)
                if not sol_seen: break
            return
        yield from recur(1, float("inf") if num_max is None else num_max, len(p_exp_lst) - 1, p_remain=p_exp_dict[p_exp_lst[-1]], p_idx_mn=0)
        return

    res = 0
    for factorisation in ps.factorisationsGenerator(hn_div_6):
        exp_dict = {}
        for fact in factorisation:
            exp_dict[fact - 1] = exp_dict.get(fact - 1, 0) + 1
        #print(honeycomb_number, hn_div_6, factorisation, exp_dict)
        term = 0
        for num in integersWithGivenPrimeFactorsAndPrimeExponentsGenerator(
            exp_dict,
            md3_1_p_lst,
            num_max=num_mx,
        ):
            #print(f"calculating count for power of primes congruent to 1 mod 3 component = {num}")
            remain = num_mx // num
            while remain:
                j = bisect.bisect_right(md3_2_p_prod_sq_lst, remain)
                #print(remain, j)
                term += j + 1
                remain //= 3
        #print(f"term for the prime exponents {exp_dict} = {term}")
        res += term
    return res
    
# Problem 355
def largestIntegerNotExceedingNWithGivenPrimeFactors(
    n: int,
    primes: set[int],
    must_have_all_prime_factors: bool=False,
) -> int:
    num0 = 1
    if num0 > n: return -1
    if must_have_all_prime_factors:
        for p in primes:
            num0 *= p
            if num0 > n: return -1
    p_lst = sorted(primes)
    n_p = len(p_lst)
    #p_inds = [0] * n_p
    res = num0
    candidates = [num0 * p for p in p_lst]
    heapq.heapify(candidates)
    
    while candidates:
        #print(candidates)
        num = heapq.heappop(candidates)
        res = num
        while candidates and candidates[0] == num:
            heapq.heappop(candidates)
        for p in primes:
            num2 = num * p
            if num2 > n: break
            heapq.heappush(candidates, num2)
    return res
        
def largestValueSumForDisjointSetsBruteForce(
    set_values: list[tuple[set[int], int]],
) -> int:
    set_vals = sorted(set_values, key=lambda x: CustomFraction(-x[1], len(x[0])))
    print(set_vals)
    n_sets = len(set_vals)
    sm_rem_ub = [0] * (n_sets + 1)
    for i in reversed(range(n_sets)):
        sm_rem_ub[i] = sm_rem_ub[i + 1] + set_vals[i][1]
    #print(add_rem_ub)
    res = [0]
    curr_incl_nums = set()

    def backtrack(idx: int, curr_sm: int) -> None:
        #if idx < 10: print(idx)
        #res[0] = max(res[0], curr_sm)
        if idx == n_sets or curr_sm + sm_rem_ub[idx] <= res[0]: return

        nonlocal curr_incl_nums

        if curr_incl_nums.isdisjoint(set_vals[idx][0]):
            # Include the set at index idx
            curr_incl_nums.update(set_vals[idx][0])
            curr_sm2 = curr_sm + set_vals[idx][1]
            if curr_sm2 > res[0]:
                res[0] = curr_sm2
                print(f"new best add = {res[0]}")
            backtrack(idx + 1, curr_sm2)
            curr_incl_nums -= set_vals[idx][0]
        # Exclude the set at index idx
        backtrack(idx + 1, curr_sm)
        return

    backtrack(0, 0)
    return res[0]

def largestValueSumForDisjointSets(
    set_values: list[tuple[set[int], int]],
) -> int:
    # Using integer linear programming
    # TODO- try to implement the linear programming algorithm from
    # scratch
    nums = set()
    for st, _ in set_values:
        nums |= st
    nums = sorted(nums)
    nums_dict = {num: i for i, num in enumerate(nums)}
    
            
    n_nums = len(nums)
    n_sets = len(set_values)

    # Constraint matrix
    mat = np.zeros((n_nums, n_sets))
    num_incl_sets = [[] for _ in range(len(nums))]
    for j, (st, _) in enumerate(set_values):
        for num in st:
            i = nums_dict[num]
            num_incl_sets[i].append(j)
            mat[i, j] = 1.
    constraints = sp_opt.LinearConstraint(mat, lb=0, ub=1)
    bounds = sp_opt.Bounds(0, 1)
    integrality = np.ones(n_sets)
    vec = np.array([-x[1] for x in set_values])
    res = sp_opt.milp(c=vec, constraints=constraints, bounds=bounds, integrality=integrality)
    if not res.success:
        raise ValueError(f"integer linear programming algorithm scipy.optimize.milp failed to find solution:\n{res.message}")
    print(type(res.fun), res.fun)
    return round(-res.fun)


def maximalCoprimeSubsetSum(
    num_max: int,
    ps: Optional[PrimeSPFsieve]=None,
) -> int:
    if ps is None:
        ps = PrimeSPFsieve()
    ps.extendSieve(num_max)
    res = 1
    p_pows_mx = {}
    for p in ps.primeGenerator(p_max=num_max):
        #if p > num_max: break
        curr = p
        while True:
            nxt = curr * p
            if nxt > num_max: break
            curr = nxt
        p_pows_mx[p] = curr
        res += curr

    def listPartitionsGenerator(lst: list[Any], excl_full_lst: bool=False) -> Generator[list[tuple[int]], None, None]:

        curr = []
        def recur(idx: int) -> Generator[list[tuple[int]], None, None]:
            #print(curr, idx)
            if idx == len(lst):
                if not excl_full_lst or len(curr) > 1:
                    yield [tuple(x) for x in curr]
                return
            for i in range(len(curr)):
                curr[i].append(lst[idx])
                yield from recur(idx + 1)
                curr[i].pop()
            curr.append([lst[idx]])
            yield from recur(idx + 1)
            curr.pop()
            return
        yield from recur(0)
        return

    #candidates = {}
    comb_sets = []
    for num in reversed(range(4, num_max + 1)):
        p_facts = ps.primeFactors(num)
        if len(p_facts) <= 1: continue
        num2 = 0
        for p in p_facts:
            num2 += p_pows_mx[p]
            if num2 >= num: break
        else:
            #print(num, p_facts)
            #candidates[num] = (p_facts, num - num2)
            if len(p_facts) <= 2:
                #candidates[num] = (set(p_facts), num - num2)
                comb_sets.append((set(p_facts), num - num2))
                continue
            parts = []
            for partitioning in listPartitionsGenerator(p_facts, excl_full_lst=True):
                if len(partitioning) == len(p_facts): continue
                #dprint(p_facts, partitioning)
                num3 = 0
                vals = []
                for part in partitioning:
                    num4 = largestIntegerNotExceedingNWithGivenPrimeFactors(num_max, part, must_have_all_prime_factors=True)
                    vals.append((part, num4))
                    num3 += num4
                    if num3 > num:
                        break
                else:
                    parts.append((vals, num3))
                    continue
                break
            else:
                #if len(p_facts) > 2:
                print(p_facts, num, parts)
                #candidates[num] = (set(p_facts), num - num2)
                comb_sets.append((set(p_facts), num - num2))

    return res + largestValueSumForDisjointSets(comb_sets)

    """
    comb_sets.sort(key=lambda x: CustomFraction(-x[1], len(x[0])))
    print(len(comb_sets))
    n_comb_sets = len(comb_sets)
    add_rem_ub = [0] * (n_comb_sets + 1)
    for i in reversed(range(n_comb_sets)):
        add_rem_ub[i] = add_rem_ub[i + 1] + comb_sets[i][1]
    #print(add_rem_ub)
    add_best = [0]
    curr_incl_nums = set()

    def backtrack(idx: int, curr_add: int) -> None:
        if idx < 10: print(idx)
        #add_best[0] = max(add_best[0], curr_add)
        if idx == n_comb_sets or curr_add + add_rem_ub[idx] <= add_best[0]: return

        nonlocal curr_incl_nums

        if curr_incl_nums.isdisjoint(comb_sets[idx][0]):
            # Include the set at index idx
            curr_incl_nums.update(comb_sets[idx][0])
            curr_add2 = curr_add + comb_sets[idx][1]
            if curr_add2 > add_best[0]:
                add_best[0] = curr_add2
                print(f"new best add = {add_best[0]}")
            backtrack(idx + 1, curr_add2)
            curr_incl_nums -= comb_sets[idx][0]
        # Exclude the set at index idx
        backtrack(idx + 1, curr_add)
        return

    backtrack(0, 0)
    return res + add_best[0]
    """
    """
    #print(candidates)
    #print(len(candidates))
    print(res)
    #gt_2_cnt = 0
    n_p_facts_cnts = {}
    for p_facts, _ in candidates.values():
        n_p = len(p_facts)
        n_p_facts_cnts[n_p] = n_p_facts_cnts.get(n_p, 0) + 1
    print(n_p_facts_cnts)
    #print(min(candidates.keys()))
    
    return 0
    """


# Problem 356
def specialCubicLargestRoot(n: int) -> float:
    """
    Calculates the largest root of the cubic polynomial:
     g(x) = x ** 3 - 2 ** 2 * x ** 2 + n
    """
    return (1 << n) * (1 + 2 * math.cos(math.acos(1 - 27 * n / (2 * (1 << (3 * n)))) / 3)) / 3

def specialCubicLargestRootToPowerSeriesTermsGenerator(
    n: int,
    exp: int,
    #res_md: Optional[int]=None,
) -> Generator[CustomFraction, None, None]:
    #addMod = (lambda x, y: x + y) if res_md is None else (lambda x, y: (x + y) % res_md)
    #mulMod = (lambda x, y: x * y) if res_md is None else (lambda x, y: (x * y) % res_md)
    def binom(n: int, k: int) -> int:
        if n >= 0:
            res = math.comb(n, k) if k >= 0 else 0
            return res# if res_md is None else res % res_md
        k = max(k, n - k)
        if k < 0: return 0
        res = 1
        for k_ in range(k):
            res *= n - k_
        res //= math.factorial(k)
        return res# if res_md is None else res % res_md

    #yield CustomFraction(pow(2, n, res_md), 1)

    for m in itertools.count(1):
        print(3 * m - exp - 1, m - 1, binom(3 * m - exp - 1, m - 1))
        term = CustomFraction(-exp * binom(3 * m - exp - 1, m - 1) * (n ** m) * (1 << (exp * n)), m * n * (1 << (3 * m * n)))
        #if pow2 > 0: term /= (1 << pow2)
        #elif pow2 < 0: term *= (1 << (-pow2))
        yield term

def specialCubicLargestRootToPowerFloor(
    n: int,
    exp: int,
    res_md: Optional[int]=None,
) -> int:
    # Using identities that for exp >= 3 * m (where m is an integer):
    #  -exp * ((3 * m - exp - 1) choose (m - 1)) = (-1) ** (m - 1) * ((exp - 2 * m - 1) choose (m - 1))
    # and:
    #  exp * ((exp - 2 * m - 1) choose (m - 1)) = m * (((exp - 2 * m) choose m) + 2 * ((exp - 2 * m - 1) choose (m - 1)))

    # recurrence relation for the sum over m from 1 to exp // 3 of
    #  t(m) = m * (((exp - 2 * m) choose m)
    # for exp >= 6 is:
    #  S(exp) = 2 * S(exp - 1) - S(exp - 2) + 2 * S(exp - 3) - 2 * S(exp - 4) - S(exp - 6)
    # with initial conditions S(0) = 0, S(1) = 0, S(2) = 0, S(3) = 1, S(4) = 2, S(5) = 3

    # recurrence relation for the sum over m from 1 to exp // 3 of
    #  t(m) = m * (((exp - 2 * m - 1) choose (m - 1))
    # for exp >= 6 is also:
    #  S(exp) = 2 * S(exp - 1) - S(exp - 2) + 2 * S(exp - 3) - 2 * S(exp - 4) - S(exp - 6)
    # but with initial conditions S(0) = 0, S(1) = 0, S(2) = 0, S(3) = 1, S(4) = 1, S(5) = 1

    # homogeneous recurrence relation for the sum over m from 1 to exp // 3 of
    #  t(m) = (exp / m) * ((exp - 2 * m - 1) choose (m - 1)) * (-1) ** m * n ** (m - 1) * 2 ** ((q - 3 * m) * n)
    # for exp >= 5 is:
    #  S(exp) = 2 ** (n + 1) * S(exp - 1) - 2 ** (2 * n) * S(exp - 2) - n * S(exp - 3) + n * 2 ** n * S(exp - 4)
    # with initial conditions S(1) = 0, S(2) = 0, S(3) = -3, S(4) = -3 * 2 ** n

    # Waring's formula:
    # The sum over the roots of a degree d monic polynomial:
    #    P(x) = a_0 + a_1 * t + a_2 * t ** 2 + ... + a_(d - 1) * t ** (d - 1) + t ** d
    # of their q:th powers is:
    #  (sum over all k_0, k_1, ..., k_(d - 1) for which d * k_0 + (d - 1) * k_1 + ... + k_(d - 1) = q)
    #     q * (multinomial k_0, k_1, ..., k_(d - 1)) * (-a_0) ** k_0 * (-a_1) ** k_1 * ... * (-a_(d - 1)) ** k_(d - 1) / (k_0 + k_1 + ... + k_(d - 1))
    # For cubic monic polynomials, this becomes:
    #  (sum over k_1 from 0 to floor(q / 2)) (sum over k_0 from 0 to floor(q - 2 * k_2) / 3))
    #     q * (multinomial (q - 2 * k_1 - 3 * k_0), k_2, k_3) * (-a_0) ** k_0 * (-a_1) ** k_1 * (-a_2) ** (q - 2 * k_1 - 3 * k_3) / (q - k_1 - 2 * k_0)
    # In this case, we have that a_1 is 0, which means that all terms for which k_1
    # is non-zero are zero. Therefore, the sum over the roots of this type of monic
    # cubic polynomial of their q:th powers is:
    #  (sum over k_0 from 0 to floor(q / 3))
    #     q * ((q - 2 * k_0) choose (k_0)) * (-a_0) ** k_0 * (-a_2) ** (q - 3 * k_0) / (q - 2 * k_0)
    # In this case, a_0 = n and a_2 = -(2 ** n), giving the sum over the roots to
    # their q:th power as:
    #  (sum over k_0 from 0 to floor(q / 3))
    #     q * ((q - 2 * k_0) choose (k_0)) * (-n) ** k_0 * 2 ** (n * (q - 3 * k_0)) / (q - 2 * k_0)
    # This sum, S(q) has the homogeneous linear recurrence relation for q >= 3:
    #  S(q) = 2 ** n * S(q - 1) - n * S(q - 3)
    # with initial conditions S(0) = 3, S(1) = 2 ** n, S(2) = 2 ** (2 * n
    
    #if n == 1:
    #    return 
    if not exp: return 1

    addMod = (lambda x, y: x + y) if res_md is None else (lambda x, y: (x + y) % res_md)
    mulMod = (lambda x, y: x * y) if res_md is None else (lambda x, y: (x * y) % res_md)

    def matrixMultiply(mat1: list[list[int]], mat2: list[list[int]], res_md: Optional[int]=None) -> list[list[int]]:
        # Assumes mat1 and mat2 are valid matrices (i.e. all of their
        # respective sub-lists have the same length)
        shape1 = (len(mat1), len(mat1[0]))
        shape2 = (len(mat2), len(mat2[0]))
        if shape1[1] != shape2[0]:
            raise ValueError(
                "The number of columns of mat1 must match the"
                "number of rows of mat2"
            )

        addMod = (lambda x, y: x + y) if res_md is None else (lambda x, y: (x + y) % res_md)
        mulMod = (lambda x, y: x * y) if res_md is None else (lambda x, y: (x * y) % res_md)

        res = [[0] * shape2[1] for _ in range(shape1[0])]
        for i1 in range(shape1[0]):
            for i2 in range(shape2[1]):
                for j in range(shape1[1]):
                    res[i1][i2] = addMod(res[i1][i2], mulMod(mat1[i1][j], mat2[j][i2]))
        return res

    def applyMatrixToVector(mat: list[list[int]], vec: list[int], res_md: Optional[int]=None) -> list[int]:
        # Assumes mat is a valid matrix (i.e. all of its
        # sub-lists have the same length)
        mat_shape = (len(mat), len(mat[0]))
        vec_len = len(vec)
        if vec_len != mat_shape[1]:
            raise ValueError(
                "The number of columns in mat and the length of vec "
                "must be equal."
            )

        addMod = (lambda x, y: x + y) if res_md is None else (lambda x, y: (x + y) % res_md)
        mulMod = (lambda x, y: x * y) if res_md is None else (lambda x, y: (x * y) % res_md)

        res = [0] * mat_shape[0]
        for i, row in enumerate(mat):
            for j in range(vec_len):
                res[i] = addMod(res[i], mulMod(row[j], vec[j]))
        return res

    def matrixPow(mat: list[list[int]], exp, res_md: Optional[int]=None) -> list[int]:
        mat_shape = (len(mat), len(mat[0]))
        if mat_shape[0] != mat_shape[1]:
            raise ValueError(
                "mat must be a square matrix"
            )
        mat_sz = mat_shape[0]
        

        #addMod = (lambda x, y: x + y) if res_md is None else (lambda x, y: (x + y) % res_md)
        #mulMod = (lambda x, y: x * y) if res_md is None else (lambda x, y: (x * y) % res_md)

        exp2 = exp
        if exp2 & 1:
            res = mat
        else:
            res = [[0] * mat_sz for _ in range(mat_sz)]
            for i in range(mat_sz): res[i][i] = 1
        exp2 >>= 1
        mat_pow2 = mat
        while exp2:
            mat_pow2 = matrixMultiply(mat_pow2, mat_pow2, res_md=res_md)
            if exp2 & 1:
                res = matrixMultiply(res, mat_pow2)
            exp2 >>= 1
        return res

    if n == 1:
        # cubic equation x ** 3 - 2 * x ** 2 + 1 = 0 factorises as:
        #  (x - 1) * (x ** 2 - x - 1) = 1
        # The solutions are therefore:
        #   x = 1, x = phi, x = -1 / phi
        # where phi = (1 + sqrt(5)) / 2 is the golden ratio
        # Since phi > 1, phi is the largest of these roots
        # phi ** n = L_n if n is odd else L_n - 1
        # where L_n is the n:th Lucas number
        mat = [
            [0, 1],
            [1, 1],
        ]
        vec_init = [2, 1]
        Ln = 0
        if exp < len(mat):
            Ln = vec_init[exp]
        else:
            mat2 = matrixPow(mat, exp - len(mat) + 1, res_md=res_md)
            for num1, num2 in zip(mat2[-1], vec_init):
                Ln = addMod(Ln, mulMod(num1, num2))
        return Ln - (not n & 1)
        


    mat = [
        [0, 1, 0],
        [0, 0, 1],
        [-n, 0, pow(2, n, res_md)],
    ]

    #vec_init1 = [0, 0, 0, 1, 2, 3]
    #vec_init2 = [0, 0, 0, 1, 1, 1]

    vec_init = [3, pow(2, n, res_md), pow(2, n << 1, res_md)]

    if res_md is not None:
        mat = [[x % res_md for x in row] for row in mat]
        vec_init = [x % res_md for x in vec_init]

    


    #mat_sq = matrixPow(mat, 2, res_md=res_md)


    #res = mulMod, pow(n, m - 1)), pow(2, (exp - 3 * m) * n, res_md)
    

    rt_pow_sm = 0
    if exp < len(mat):
        rt_pow_sm = vec_init[exp]
    else:
        mat2 = matrixPow(mat, exp - len(mat) + 1, res_md=res_md)
        for num1, num2 in zip(mat2[-1], vec_init):
            rt_pow_sm = addMod(rt_pow_sm, mulMod(num1, num2))

    #print(mat)
    #print(mat_sq)
    # For n >= 2, the smallest root is in the range (-1, 0)
    # and the middle root is in the range (0, 1), with their
    # sum being positive (and necessarily less than 1). Consequently,
    # the sum of those two roots to any positive odd power is in the
    # range (0, 1), and to any positive even power is in the range
    # (0, 2).
    # Furthermore, the absolute values of both of these two roots
    # is strictly decreasing as n increases, and so for a given even
    # power, their sum to that power is also decreasing, and as
    # the even power increases for a given n, the sum of the two
    # roots is strictly decreasing (this is straightforward to show).
    # For n = 2, the sum of the squares of the smaller two roots
    # is greater than 1 (approx 1.0525103), but the sum of the 4th
    # powers of those roots is less than 1, and for n = 3 the sum
    # of the squares of the smaller two roots is less than 1.
    # It therefore follows that the sum of the positive powers of
    # the smaller of the two roots for given n is in the range
    # (0, 1) for every positive integer n and every positive power
    # except for n = 2 and the power of 2, for which it is in the
    # range (1, 2)

    return rt_pow_sm - 1 - (n == 2 and exp == 2)
    """
    addMod = (lambda x, y: x + y) if res_md is None else (lambda x, y: (x + y) % res_md)
    mulMod = (lambda x, y: x * y) if res_md is None else (lambda x, y: (x * y) % res_md)

    res = addMod(pow(2, n * exp, res_md), -1)
    #print(res)
    binom1 = exp - 2
    binom2 = 1
    m_max = (exp // 3)
    for m in range(1, m_max + 1):
        if not m % (10 ** 4): print(f"m = {m} (of {m_max})")
        #term = mulMod(mulMod(addMod(math.comb(exp - 2 * m, m), 2 * math.comb(exp - 2 * m - 1, m - 1)), pow(n, m - 1)), pow(2, (exp - 3 * m) * n, res_md))
        term = mulMod(mulMod(addMod(binom1, 2 * binom2), pow(n, m - 1)), pow(2, (exp - 3 * m) * n, res_md))
        binom1 *= ((exp - 3 * m - 1) * (exp - 3 * m - 2) * (exp - 3 * m - 3))
        binom1 //= m + 1
        binom1 //= exp - 2 * m
        binom1 //= exp - 2 * m - 1
        binom2 *= ((exp - 3 * m) * (exp - 3 * m - 1) * (exp - 3 * m - 2))
        binom2 //= m
        binom2 //= exp - 2 * m - 1
        binom2 //= exp - 2 * m - 2
        res = addMod(res, -term) if m & 1 else addMod(res, term)
        #print(term, res)
    return res
    """

def specialCubicLargestRootsToPowerFloorSum(
    n_min: int=1,
    n_max: int=30,
    exp: int=987654321,
    res_md: Optional[int]=10 ** 8,
) -> int:
    """
    Solution to Project Euler #356
    """
    addMod = (lambda x, y: x + y) if res_md is None else (lambda x, y: (x + y) % res_md)
    res = 0
    for n in range(n_min, n_max + 1):
        term = specialCubicLargestRootToPowerFloor(n, exp, res_md)
        print(f"n = {n}, term = {term}")
        res = addMod(res, term)
    return res


# Problem 357
def allFactorPairSumsPrimeSum(n_max: int=10 ** 8) -> int:
    """
    Solution to Project Euler #357
    """
    ps = SimplePrimeSieve(n_max + 1)

    #def primeTest(num: int) -> int:
    #    return ps.millerRabinPrimalityTestWithKnownBounds(num, max_n_additional_trials_if_above_max=10)[0]
    def primeTest(num: int) -> bool:
        return ps.isPrime(
            num,
            extend_sieve=False,
            extend_sieve_sqrt=False,
            use_miller_rabin_screening=True,
            n_miller_rabin_trials=10,
        )

    p_i_mx = len(ps.p_lst) if not ps.p_lst or ps.p_lst[-1] <= n_max + 1 else bisect.bisect_right(ps.p_lst)
    res = 0
    for p_i in range(p_i_mx):
        p = ps.p_lst[p_i]
        num = p - 1
        #print(f"num = {num}")
        for fact1 in range(2, isqrt(num) + 1):
            fact2, r = divmod(num, fact1)
            if r: continue
            #print(fact1, fact2, fact1 + fact2)
            if not primeTest(fact1 + fact2):
                break
        else:
            res += num
            #print(num)
            continue
    return res

# Problem 358
def cyclicNumbersWithGivenPrefixAndSuffixCount(
    pref_val: int,
    pref_n_dig: int,
    suff_val: int,
    suff_n_dig: int,
    base: int=10,
) -> list[int]:
    if not pref_val:
        raise ValueError("pref_val must be a strictly positive integer")
    pref_nines = (base ** pref_n_dig) - 1
    if pref_val > pref_nines:
        raise ValueError("pref_val can contain at most pref_n_dig digits when represented in the chosen base")

    mult_rng = [max(((pref_nines - 1) // (pref_val + 1)) + 1, pref_n_dig + suff_n_dig + 1), ((pref_nines - 1) // pref_val) + 1]
    it = range(mult_rng[0] + (not mult_rng[0] & 1), mult_rng[1], 2)
    if mult_rng[0] <= 2:
        it = itertools.chain([2], it)
    #mult_rng[0] += not mult_rng[0] & 1
    print(f"multiple range = [{mult_rng[0]}, {mult_rng[1] - 1}]")
    #res = []
    suff_digs = []
    num = suff_val
    while num:
        num, d = divmod(num, base)
        suff_digs.append(d)
    cnt = 0
    ps = SimplePrimeSieve()
    #def primeTest(num: int) -> int:
    #    return ps.millerRabinPrimalityTestWithKnownBounds(num, max_n_additional_trials_if_above_max=10)[0]
    def primeTest(num: int) -> bool:
        return ps.isPrime(
            num,
            extend_sieve=False,
            extend_sieve_sqrt=False,
            use_miller_rabin_screening=True,
            n_miller_rabin_trials=10,
        )
    for mult in it:
        #print(f"mult = {mult}")
        if not primeTest(mult) or not base % mult: continue
        prod = mult * suff_val
        if (prod + 1) % (base ** suff_n_dig):
            continue
        print(f"mult value {mult} passed initial screen")
        n_dig = mult - 1
        """
        nines = (base ** n_dig) - 1
        num, r = divmod(nines, mult)
        print(f"n_dig = {n_dig}, mult = {mult}, num = {num}, r = {r}")
        #print(num % (base ** suff_n_dig))
        if r or num % (base ** suff_n_dig) != suff_val: continue
        print(num)
        res.append(num)
        """
        curr = 0
        #seen = {0}
        rpt_seen = False
        print("prefix:")
        for i in range(pref_n_dig):
            d, curr = divmod(base * (curr + 1) - 1, mult)
            #print(i, curr)
            if not curr: rpt_seen = True
            print(d)
            #if curr in seen:
            #    rpt_seen = True
            #seen.add(curr)
        if rpt_seen:
            print("recurrence found early")
            continue
        for i in range(pref_n_dig, n_dig - suff_n_dig):
            #if i and not i % (10 ** 7): print(f"processed first {i} digits (of {n_dig})")
            d, curr = divmod(base * (curr + 1) - 1, mult)
            #print(d, curr)
            if not curr:
                rpt_seen = True
                break
        if rpt_seen:
            print("recurrence found early")
            continue
        print("suffix:")
        for i in range(suff_n_dig - 1):
            d, curr = divmod(base * (curr + 1) - 1, mult)
            #print(d, curr)
            print(d)
            if d != suff_digs[~i]:
                print(f"discrepency with expected digit value ({suff_digs[~i]})")
                break
            elif not curr:
                print("recurrence found early")
                break
        else:
            d, curr = divmod(base * (curr + 1) - 1, mult)
            print(d)
            if d != suff_digs[0]:
                print(f"discrepency with expected digit value ({suff_digs[0]})")
                break
            if curr:
                print(f"division has non-zero remainder")
                continue
            print(f"solution found for mult = {mult}")
            cnt += 1
    print(f"solution count = {cnt}")
    """
    for n_dig in range(pref_n_dig + suff_n_dig, max_n_dig):
        nines = (base ** n_dig) - 1
        print(f"n_dig = {n_dig}")
        for mult in range(*mult_rng):
            
            num, r = divmod(nines, mult)
            #print(f"n_dig = {n_dig}, mult = {mult} num = {num}, r = {r}")
            #print(num % (base ** suff_n_dig))
            if r or num % (base ** suff_n_dig) != suff_val: continue
            print(num)
            res.append(num)
    """ 
    return cnt

def cyclicNumbersWithGivenPrefixAndSuffixDigitSums(
    pref_val: int,
    pref_n_dig: int,
    suff_val: int,
    suff_n_dig: int,
    base: int=10,
) -> list[int]:
    """
    Solution to Project Euler #358
    """
    # TODO- look into the solutions on the Project Euler forum, specifically
    # those that use that the sum of digits is (base - 1) * (p - 1) / 2
    if not pref_val:
        raise ValueError("pref_val must be a strictly positive integer")
    pref_nines = (base ** pref_n_dig) - 1
    if pref_val > pref_nines:
        raise ValueError("pref_val can contain at most pref_n_dig digits when represented in the chosen base")

    mult_rng = [max(((pref_nines - 1) // (pref_val + 1)) + 1, pref_n_dig + suff_n_dig + 1), ((pref_nines - 1) // pref_val) + 1]
    it = range(mult_rng[0] + (not mult_rng[0] & 1), mult_rng[1], 2)
    if mult_rng[0] <= 2:
        it = itertools.chain([[2], it])
    #mult_rng[0] += not mult_rng[0] & 1
    print(f"multiple range = [{mult_rng[0]}, {mult_rng[1] - 1}]")
    res = []
    suff_digs = []
    num = suff_val
    while num:
        num, d = divmod(num, base)
        suff_digs.append(d)
    #cnt = 0
    ps = SimplePrimeSieve()
    #def primeTest(num: int) -> int:
    #    return ps.millerRabinPrimalityTestWithKnownBounds(num, max_n_additional_trials_if_above_max=10)[0]
    def primeTest(num: int) -> bool:
        return ps.isPrime(
            num,
            extend_sieve=False,
            extend_sieve_sqrt=False,
            use_miller_rabin_screening=True,
            n_miller_rabin_trials=10,
        )
    for mult in it:
        if not primeTest(mult) or not base % mult: continue
        prod = mult * suff_val
        if (prod + 1) % (base ** suff_n_dig):
            continue
        print(f"multiplier value {mult} passed initial screen")
        n_dig = mult - 1
        curr = 0
        #seen = {0}
        rpt_seen = False
        ans = 0
        for i in range(n_dig - suff_n_dig):
            #if i and not i % (10 ** 7): print(f"processed first {i} digits (of {n_dig})")
            d, curr = divmod(base * (curr + 1) - 1, mult)
            ans += d
            #print(d, curr)
            if not curr:
                rpt_seen = True
                break
        if rpt_seen:
            print("recurrence found early")
            continue
        print("suffix:")
        for i in range(suff_n_dig - 1):
            d, curr = divmod(base * (curr + 1) - 1, mult)
            #print(d, curr)
            print(d)
            if d != suff_digs[~i]:
                print(f"discrepency with expected digit value ({suff_digs[~i]})")
                break
            elif not curr:
                print("recurrence found early")
                break
            ans += d
        else:
            d, curr = divmod(base * (curr + 1) - 1, mult)
            print(d)
            if d != suff_digs[0]:
                print(f"discrepency with expected digit value ({suff_digs[0]})")
                break
            if curr:
                print(f"division has non-zero remainder")
                continue
            ans += d
            print(f"solution found for mult = {mult}")
            res.append(ans)
    #print(f"solution count = {cnt}")
    """
    for n_dig in range(pref_n_dig + suff_n_dig, max_n_dig):
        nines = (base ** n_dig) - 1
        print(f"n_dig = {n_dig}")
        for mult in range(*mult_rng):
            
            num, r = divmod(nines, mult)
            #print(f"n_dig = {n_dig}, mult = {mult} num = {num}, r = {r}")
            #print(num % (base ** suff_n_dig))
            if r or num % (base ** suff_n_dig) != suff_val: continue
            print(num)
            res.append(num)
    """ 
    return res

# Problem 359
def hilbertNewHotelBruteForce(f: int, r: int) -> int:
    res = [(0, -1) for _ in range(f)]
    sqs = [0]
    for num in itertools.count(1):
        for floor in range(1, f + 1):
            if not res[floor - 1][0]:
                res[floor - 1] = (1, num)
                print(floor, num)
                break
            num2 = num + res[floor - 1][1]
            while sqs[-1] < num2:
                sqs.append(len(sqs) ** 2)
            j = bisect.bisect_left(sqs, num2)
            if sqs[j] == num2:
                res[floor - 1] = (res[floor - 1][0] + 1, num)
                #if res[floor - 1][0] == 2:
                #    print(floor, *res[floor - 1])
                break
        else: continue
        if res[f - 1][0] == r:
            break#return res[floor - 1][-1]
    #print(sqs)
    print(res)
    return res[floor - 1][-1]

def hilbertNewHotel(f: int, r: int) -> int:
    # TODO- prove these formulae
    if f == 1:
        return (r * (r + 1)) >> 1
    res = (f + r) ** 2
    if f & 1:
        res -= (2 * f + 3 * r - 1) if r & 1 else (4 * f + 3 * r - 3)
    else:
        res -= (2 * f + r) if r & 1 else (r)

    return res >> 1

def hilbertNewHotelFactorisationSum(
    f_r_prod: int=71328803586048,
    ps: Optional[PrimeSPFsieve]=None,
    res_md: Optional[int]=10 ** 8,
) -> int:
    addMod = (lambda x, y: x + y) if res_md is None else (lambda x, y: (x + y) % res_md)
    pf = calculatePrimeFactorisation(f_r_prod, ps=ps)
    def factorGenerator(pf: dict[int, int]) -> Generator[int, None, None]:
        p_lst = sorted(pf.keys())
        n_p = len(p_lst)
        def recur(idx: int=0, curr: int=1) -> Generator[int, None, None]:
            if idx == n_p:
                yield curr
                return
            p = p_lst[idx]
            for _ in range(pf[p] + 1):
                yield from recur(idx=idx + 1, curr=curr)
                curr *= p
            return
        yield from recur(idx=0, curr=1)

    res = 0
    for f in factorGenerator(pf):
        r = f_r_prod // f
        res = addMod(res, hilbertNewHotel(f, r))

    return res

# Problem 360
def sphereIntegerPointsManhattanDistanceToOriginSumBruteForce(rad: int=10 ** 10) -> int:
    r = rad
    if rad <= 0: return 0
    r_sq = r * r
    res = 6 * r
    print((0, 0, r), 6)
    z_min = isqrt(max(r_sq // 3 - 1, 0)) + 1
    z_max = r - 1
    for z in range(z_min, z_max + 1):
        z_sq = z * z
        rem = r_sq - z_sq
        y_min = isqrt((rem - 1) >> 1) + 1
        y_max = isqrt(rem)
        if not rem & 1:
            y_sq = y_min * y_min
            x_sq = rem - y_sq
            if x_sq == y_sq:
                print((y_min, y_min, z), 8 * (1 + 2 * (y_min != z)))
                res += 8 * (1 + 2 * (y_min != z)) * (z + 2 * y_min)
                y_min += 1
        for y in range(y_min, min(y_max + 1, z)):
            #print(f"z = {z}, x = {x}")
            x_sq = rem - y * y
            x = isqrt(x_sq)
            if x * x != x_sq: continue
            print((x, y, z), 24 * (1 + bool(x)))
            res += 24 * (1 + bool(x)) * (x + y + z)
        if y_min > y_max or y_max < z: continue
        x_sq = rem - z_sq
        x = isqrt(x_sq)
        if x * x != x_sq: continue
        print((x, z, z), 12 * (1 + bool(x)))
        res += 12 * (1 + bool(x)) * (x + 2 * z)
    return res

"""
def sumOfTwoSquaresSolutionsCount(
    target: int,
    ps: Optional[PrimeSPFsieve]=None,
) -> int:
    ""
    Calculates the number of ordered integer pairs (a, b) for which:
        a ** 2 + b ** 2 = target
    Note that this includes solutions for which a and b are equal and
    for which a and/or b is/are negative.
    ""
    if not target: return 1
    elif target < 0: return 0
    res = 1
    if ps is not None:
        pf = calculatePrimeFactorisation(target, ps=ps)
        #gaussian_pf = {}
        #mult = 1
        if 2 in pf.keys():
            pf.pop(2)
        for p, f in pf.items():
            residue = p % 4
            if residue == 3:
                if f & 1:
                    #print(p, f)
                    return 0
                continue
            res *= f + 1
    else:
        ps2 = SimplePrimeSieve()
        #def primeTest(num: int) -> bool:
        #    return ps2.millerRabinPrimalityTestWithKnownBounds(num, max_n_additional_trials_if_above_max=10)[0]
        def primeTest(num: int) -> bool:
            return ps.isPrime(
                num,
                extend_sieve=False,
                extend_sieve_sqrt=False,
                use_miller_rabin_screening=True,
                n_miller_rabin_trials=10,
            )
        num = target
        if not primeTest(num):
            f = 0
            while not num & 1:
                num >>= 1
                f += 1
            #if f: print(2, f)
            if not ps2.millerRabinPrimalityTestWithKnownBounds(num)[0]:
                for p in range(3, isqrt(num) + 1, 2):
                    if p * p > num: break
                    if p % 10 ** 7 == 1:
                        print(f"num = {num}, p = {p} (of {isqrt(num)})")
                    f = 0
                    num2, r = divmod(num, p)
                    while not r:
                        num = num2
                        f += 1
                        num2, r = divmod(num, p)
                    if not f: continue
                    #print(p, f)
                    if p & 3 == 3:
                        if f & 1: return 0
                        continue
                    res *= f + 1
                    if not ps2.millerRabinPrimalityTestWithKnownBounds(num)[0]:
                        break
        if num > 1:
            #print(num, 1)
            if num & 3 == 3: return 0
            res <<= 1
    return res << 2
"""

def sumOfTwoSquaresSolutionsCountFromPrimeFactorisationBreakdown(
    target_pf: dict[int, int],
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """
    For the integer target with prime factorisation given by target_pf,
    calculates the number of non-negative ordered integer pairs (a, b)
    for which a <= b, and:
        a ** 2 + b ** 2 = target
    separating the counts into those where a and b are strictly positive, those
    those where exactly one of a and b is zero and those where both of a and b
    are zero, and further subdividing these counts into those where a and b are
    equal and those where a and b are unequal
    """
    
    res = 1
    f2 = target_pf.pop(2, 0)
    sq_status = 1 << (f2 & 1)
    for p, f in target_pf.items():
        if f & 1: sq_status = 0
        residue = p % 4
        if residue == 3:
            if f & 1:
                #print(p, f)
                res = 0
                break
            continue
        res *= f + 1
    #print(sq_status, res)
    if f2: target_pf[2] = f2 # Adding 2 back into the prime factorisation
                             # to eliminate that potential side effect
    if sq_status == 1:
        return ((0, (res - 1) >> 1), (0, 1), (0, 0))
    elif sq_status == 2:
        return ((1, (res - 1) >> 1), (0, 0), (0, 0))
    return ((0, res >> 1), (0, 0), (0, 0))

def sumOfTwoSquaresSolutionsCountBreakdown(
    target: int,
    ps: Optional[PrimeSPFsieve]=None,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """
    Calculates the number of non-negative ordered integer pairs (a, b) for which
    a <= b and:
        a ** 2 + b ** 2 = target
    separating the counts into those where a and b are strictly positive, those
    those where exactly one of a and b is zero and those where both of a and b
    are zero, and further subdividing these counts into those where a and b are
    equal and those where a and b are unequal
    """
    if target < 0: return ((0, 0), (0, 0), (0, 0))
    if not target: return ((0, 0), (0, 0), (1, 0))
    
    res = 1
    sq_status = 0
    if ps is not None:
        return sumOfTwoSquaresSolutionsCountFromPrimeFactorisationBreakdown(
            calculatePrimeFactorisation(target, ps=ps),
        )
    else:
        num = target
        f_mod2 = False
        while not num & 1:
            num >>= 1
            f_mod2 = not f_mod2
        sq_status = 1 << (f_mod2)
        for p in range(3, isqrt(num) + 1, 2):
            if p * p > num: break
            f = 0
            num2, r = divmod(num, p)
            while not r:
                num = num2
                f += 1
                num2, r = divmod(num, p)
            if not f: continue
            elif f & 1: sq_status = 0
            if p & 3 == 3:
                if f & 1: return ((0, 0), (0, 0), (0, 0))
                continue
            res *= f + 1
        if num > 1:
            sq_status = 0
            if num & 3 == 3: return ((0, 0), (0, 0), (0, 0))
            res <<= 1
    #print(sq_status, res)
    if sq_status == 1:
        return ((0, (res - 1) >> 1), (0, 1), (0, 0))
    elif sq_status == 2:
        return ((1, (res - 1) >> 1), (0, 0), (0, 0))
    return ((0, res >> 1), (0, 0), (0, 0))

def sumOfTwoSquaresSolutionsCountBreakdownCoprimeProduct(
    breakdown1: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
    breakdown2: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:

    if not sum(sum(x) for x in breakdown1) or not sum(sum(x) for x in breakdown2):
        return ((0, 0), (0, 0), (0, 0))
    if breakdown1[2][0] or breakdown2[2][0]:
        return ((0, 0), (0, 0), (1, 0))
    tot1 = ((breakdown1[0][1]) << 1) + breakdown1[0][0] + breakdown1[1][1]
    tot2 = ((breakdown2[0][1]) << 1) + breakdown2[0][0] + breakdown2[1][1]
    res = tot1 * tot2
    if breakdown1[1][1] == 1 and breakdown2[1][1] == 1:
        return ((0, (res - 1) >> 1), (0, 1), (0, 0))
    if (breakdown1[0][0] == 1 and breakdown2[1][1] == 1) or (breakdown1[1][1] == 1 and breakdown2[0][0] == 1):
        return ((1, (res - 1) >> 1), (0, 0), (0, 0))
    return ((0, res >> 1), (0, 0), (0, 0))

def sumOfTwoSquaresSolutionsCountFromBreakdown(
    target_breakdown: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
) -> int:
    return (target_breakdown[0][0] << 2) +\
        (target_breakdown[0][1] << 3) +\
        (target_breakdown[1][1] << 2) +\
        (target_breakdown[2][0])


def sumOfTwoSquaresSolutionsCount(
    target: int,
    ps: Optional[PrimeSPFsieve]=None,
) -> int:
    target_breakdown = sumOfTwoSquaresSolutionsCountBreakdown(target, ps=ps)
    return sumOfTwoSquaresSolutionsCountFromBreakdown(target_breakdown)
    #print(cnt_breakdown)
    

def sphereIntegerPointsManhattanDistanceToOriginSum(
    rad: int=10 ** 10,
    ps: Optional[PrimeSPFsieve]=None,
) -> int:
    """
    Solution to Project Euler #360
    """
    # Relies on there being no integer n for which 3 * n ** 2
    # is a square (follows from the prime factorisation having
    # an odd power of 3)
    #r_sq = r * r

    # Note that for even rad, all of x, y and z must be even
    # given that if any of them are odd, mod 4 the sum of the
    # squares would be between 1 and 3 inclusive, while the radius
    # squared would be 0. By induction it therefore follows that
    # for each solution each of x, y and z are divisible by 2 ** m
    # where m is the exponent of 2 in the prime factorisation of
    # rad.

    prnt_intvl = 10 ** 5
    
    rad2 = rad
    pow2 = 0
    while not rad2 & 1:
        rad2 >>= 1
        pow2 += 1
    res = rad2
    prev_prnt_div = 0

    if ps is not None:
        print("extending prime sieve")
        ps.extendSieve(rad2 << 1)
        print("finished extending prime sieve")
    
    for z in range(0, rad2):
        #z_sq = z * z
        #rem = r_sq - z_sq
        rem_facts = [rad2 - z, rad2 + z]
        cnt = 1
        g = gcd(*rem_facts)
        
        g_pf = calculatePrimeFactorisation(g, ps=ps)
        #print(f"rad = {rad}, z = {z}, rem_facts = {rem_facts}, g = {g}, g_pf = {g_pf}")
        common_pf = {}
        for p in g_pf.keys():
            #print(f"p = {p}")
            common_pf[p] = 0
            for j in range(2):
                num2, r = divmod(rem_facts[j], p)
                while not r:
                    rem_facts[j] = num2
                    common_pf[p] += 1
                    num2, r = divmod(rem_facts[j], p)
        
        bd = sumOfTwoSquaresSolutionsCountFromPrimeFactorisationBreakdown(common_pf)
        #print(f"common_pf = {common_pf}, bd = {bd}, post division rem_facts = {rem_facts}")
        for rem in rem_facts:
            
            bd2 = sumOfTwoSquaresSolutionsCountBreakdown(rem, ps=ps)
            
            bd = sumOfTwoSquaresSolutionsCountBreakdownCoprimeProduct(
                bd,
                bd2,
            )
            #print(rem, bd2, bd)
        
        cnt = sumOfTwoSquaresSolutionsCountFromBreakdown(bd)
        #print(f"rad = {rad}, z = {z}, overall breakdown = {bd}, count = {cnt}")
        term = z * cnt
        res += term
        curr_prnt_div = z // prnt_intvl
        if curr_prnt_div > prev_prnt_div:
            print(f"z = {z} (of {rad2}), res = {res}")
            prev_prnt_div = curr_prnt_div
        #if term:
        #    print(f"Non-zero term for z = {z}: {term}")
        #print(f"rem = {rem}, cnt = {cnt}, term = {term}")
    return (res * 6) << pow2

# Problem 362
def squareFreeFactorsCountFromPrimeFactorisationPowers(
    power_freqs: list[int],
) -> int:
    pows0 = []
    for exp, f in enumerate(power_freqs, start=1):
        pows0.extend([exp] * f)
    remain_bm = (1 << len(pows0)) - 1
    print(f"pows0 = {pows0}")
    #curr_bm = []

    #memo = {}
    def recur(prev_bm: int, remain_bm: int) -> int:
        #print(f"prev_bm = {format(prev_bm, 'b')}, remain_bm = {format(remain_bm, 'b')}, pows0 = {pows0}")
        if not remain_bm:
            #print(f"bms = {[format(x, 'b') for x in curr_bm]}")
            return 1
        elif remain_bm.bit_length() > prev_bm.bit_length():
            return 0
        #print("hi")
        # Calculating the largest sub-bitmask of remain_bm whose value as an
        # integer does not exceed prev_bm
        bm0 = prev_bm
        d = prev_bm & ~remain_bm
        if d:
            idx = d.bit_length() - 1
            bm3 = (1 << idx) - 1
            bm0 &= ~((bm3 << 1) | 1)
            bm0 |= bm3 & remain_bm
        #print(f"bm0 = {bm0}")
        res = 0
        while bm0:
            #print(f"bm0 = {bm0}")
            remain_bm2 = remain_bm
            #curr_bm.append(bm0)
            bm2 = bm0
            while bm2:
                #print(f"bm2 = {bm2}")
                bm3 = bm2 & (-bm2)
                idx = bm3.bit_length() - 1
                pows0[idx] -= 1
                if not pows0[idx]:
                    remain_bm2 ^= bm3
                bm2 ^= bm3
            res += recur(bm0, remain_bm2)
            bm2 = bm0
            while bm2:
                bm3 = bm2 & (-bm2)
                idx = bm3.bit_length() - 1
                pows0[idx] += 1
                bm2 ^= bm3
            bm0 = (bm0 - 1) & remain_bm
            #curr_bm.pop()
        #print("returning")
        return res

    res = recur(remain_bm, remain_bm)
    return res

def squareFreeFactorsCountSum(
    mn: int=2,
    mx: int=10 ** 10,
    ps: Optional[SimplePrimeSieve]=None,
) -> int:
    if ps is None:
        ps = PrimeSPFsieve()
    mn = max(mn, 2)
    if mn > mx: return 0
    ps.extendSieve(mx)
    seen_pow_freqs = {}
    pow_ff = {}
    res = 0
    for num in range(mn, mx + 1):
        #print(f"num = {num}")
        if not num % 10 ** 5:
            print(f"num = {num}")
        pf = ps.primeFactorisation(num)
        exp_mx = max(pf.values())
        freqs = [0] * exp_mx
        for f in pf.values():
            freqs[f - 1] += 1
        freqs_tup = tuple(freqs)
        if freqs_tup in seen_pow_freqs.keys():
            res += seen_pow_freqs[freqs_tup]
            pow_ff[freqs_tup] += 1
            continue
        cnt = squareFreeFactorsCountFromPrimeFactorisationPowers(freqs)
        print(f"count for {num} (power frequencies {freqs}) = {cnt}")
        seen_pow_freqs[freqs_tup] = cnt
        pow_ff[freqs_tup] = 1
        res += cnt
    #print(pow_ff)
    #print(seen_pow_freqs)
    print(len(seen_pow_freqs))
    return res

# Problem 364
def seatingOrderCountDynamicProgramming(
    n_seats: int=10 ** 6,
    ends_free: bool=True,
    res_md: Optional[int]=10 ** 8 + 7,
) -> int:
    if n_seats < 0: return 0
    if n_seats <= 2: return max(1, n_seats) % res_md
    if n_seats == 3: return (2 << ends_free) % res_md
    modAdd = (lambda x, y: x + y) if res_md is None else (lambda x, y: (x + y) % res_md)
    modMul = (lambda x, y: x * y) if res_md is None else (lambda x, y: (x * y) % res_md)
    
    q = deque()
    if ends_free:
        q.append([[], [{1: 1}]])
        q.append([[{1: 1}], []])
        q.append([[], [{2: 1}]])
    else:
        q.append([[]])
        q.append([[{1: 1}]])
        q.append([[{}, {1: 1}]])
    #print(q)
    for seat_num in range(4, n_seats + ends_free):
        #print(seat_num)
        curr = []
        three_back = q.popleft()
        for start_filled in range(ends_free + 1):
            curr.append([{} for _ in range(max(len(three_back[start_filled]) + 1, len(q[0][start_filled])))])
            for n_two_space, n_seated_dict in enumerate(three_back[start_filled]):
                curr[-1][n_two_space + 1] = {x + 1: y for x, y in n_seated_dict.items()}
            for n_two_space, n_seated_dict in enumerate(q[0][start_filled]):
                curr[-1][n_two_space] = {x + 1: modAdd(curr[-1][n_two_space].get(x + 1, 0), y) for x, y in n_seated_dict.items()}
        q.append(curr)
    #print(q)
    #if not ends_free:
    #    q.append([[]])

    fact_lst = [1, 1]
    def getFactorial(m: int) -> int:
        for num in range(len(fact_lst), m + 1):
            fact_lst.append(modMul(fact_lst[-1], num))
        return fact_lst[m]

    res = 0
    if ends_free:
        filled_lsts = q.pop()
        for n_2gaps, filled_dict in enumerate(filled_lsts[0]):
            ans = 0
            for n_filled, cnt in filled_dict.items():
                n_1gaps = n_seats - n_filled - (n_2gaps << 1) - 1
                ans = modAdd(ans, modMul(modMul(cnt, getFactorial(n_1gaps + n_2gaps)), getFactorial(n_filled)))
            res = modAdd(res, modMul(ans, modMul(pow(2, n_2gaps, res_md), getFactorial(n_2gaps + 1))))
        #print(res)
        for n_2gaps, filled_dict in enumerate(filled_lsts[1]):
            ans = 0
            for n_filled, cnt in filled_dict.items():
                n_1gaps = n_seats - n_filled - (n_2gaps << 1)
                ans = modAdd(ans, modMul(modMul(cnt, getFactorial(n_1gaps + n_2gaps)), getFactorial(n_filled)))
            res = modAdd(res, modMul(ans, modMul(pow(2, n_2gaps, res_md), getFactorial(n_2gaps))))
        #print(res)
        filled_lsts = q.pop()
        for n_2gaps, filled_dict in enumerate(filled_lsts[0]):
            ans = 0
            for n_filled, cnt in filled_dict.items():
                n_1gaps = n_seats - n_filled - (n_2gaps << 1) - 2
                #print(f"n_filled = {n_filled}, n_1gaps = {n_1gaps}, n_2gaps = {n_2gaps}")
                ans = modAdd(ans, modMul(modMul(cnt, getFactorial(n_1gaps + n_2gaps)), getFactorial(n_filled)))
            res = modAdd(res, modMul(ans, modMul(pow(2, n_2gaps, res_md), getFactorial(n_2gaps + 2))))
        #print(res)
        for n_2gaps, filled_dict in enumerate(filled_lsts[1]):
            ans = 0
            for n_filled, cnt in filled_dict.items():
                n_1gaps = n_seats - n_filled - (n_2gaps << 1) - 1
                ans = modAdd(ans, modMul(modMul(cnt, getFactorial(n_1gaps + n_2gaps)), getFactorial(n_filled)))
            res = modAdd(res, modMul(ans, modMul(pow(2, n_2gaps, res_md), getFactorial(n_2gaps + 1))))
        #print(res)
    else:
        pass
    return res

def seatingOrderCount(
    n_seats: int=10 ** 6,
    ends_free: bool=True,
    res_md: Optional[int]=10 ** 8 + 7,
    ps: Optional[SimplePrimeSieve]=None,
) -> int:
    """
    Solution to Project Euler #364
    """
    # tot = 2 * n2 + n1 + (n1 + n2 + 1) = 3 * n2 + 2 * n1 + 1
    # n1 = (tot - 3 * n2 - 1) / 2

    if n_seats < 0: return 0
    if n_seats <= 2: return max(1, n_seats) % res_md
    #if n_seats == 3: return (2 << ends_free) % res_md
    modAdd = (lambda x, y: x + y) if res_md is None else (lambda x, y: (x + y) % res_md)
    modMul = (lambda x, y: x * y) if res_md is None else (lambda x, y: (x * y) % res_md)
    #sub = (not ends_free) << 1
    res = 0

    fact_lst = [1, 1]
    def getFactorial(m: int) -> int:
        for num in range(len(fact_lst), m + 1):
            fact_lst.append(modMul(fact_lst[-1], num))
        return fact_lst[m]

    fact_inv_lst = [1, 1]
    def getFactorialInverseModuloPrime(m: int) -> int:
        if m < len(fact_inv_lst):
            if fact_inv_lst[m] is not None:
                return fact_inv_lst[m]
            lft, rgt = m, len(fact_inv_lst) - 1
            while lft < rgt:
                mid = rgt - ((rgt - lft) >> 1)
                if fact_inv_lst[mid] is None:
                    lft = mid
                else: rgt = mid - 1
            for m_ in range(lft, m - 1, -1):
                fact_inv_lst[m_] = modMul(fact_inv_lst[m_ + 1], m_ + 1)
        else:
            fact_inv_lst.extend([None] * (m - len(fact_inv_lst)))
            fact_inv_lst.append(pow(getFactorial(m), res_md - 2, res_md))
        return fact_inv_lst[m]

    if ps is None:
        ps = PrimeSPFsieve()
    def factorialRatioModulo(n: int, k: int) -> int:
        res = 1
        if k < 0 or k > n: return -1
        for p in ps.primeGenerator(p_max=n):
            cnt = 0
            m = n // p
            while m:
                #print("hi")
                cnt += m
                m //= p
            m = k // p
            while m:
                cnt -= m
                m //= p
            #dprint(f"n = {n}, k = {k}, p = {p}, m = {m}")
            if cnt:
                res = modMul(res, pow(p, cnt, res_md))
        return res

    def factorialRatioModuloPrime(n: int, k: int) -> int:
        return modMul(getFactorial(n), getFactorialInverseModuloPrime(k))
    
    def factorialRatioAbsolute(n: int, k: int) -> int:
        res = 1
        if k < 0 or k > n: return -1
        for p in ps.primeGenerator(p_max=n):
            cnt = 0
            m = n // p
            while m:
                #print("hi")
                cnt += m
                m //= p
            m = k // p
            while m:
                cnt -= m
                m //= p
            #dprint(f"n = {n}, k = {k}, p = {p}, m = {m}")
            if cnt:
                res *= pow(p, cnt)
        return res

    factorialRatio = factorialRatioAbsolute if res_md is None else (factorialRatioModuloPrime if ps.isPrime(res_md) else factorialRatioModulo)

    if ends_free:
        for n_ends, mult in [(0, 1), (1, 2), (2, 1)]:
            #print(f"n_ends = {n_ends}")
            tot = n_seats - n_ends
            for n2 in range(1 - (tot & 1), ((tot - 1) // 3) + 1, 2):
                if not ((n2 >> 1) % (10 ** 3)):
                    print(f"n_ends = {n_ends}, n2 = {n2} (of {((tot - 1) // 3)})")
                n1 = (tot - 3 * n2 - 1) >> 1
                ans = modMul(modMul(mult, pow(2, n2, res_md)), modMul(modMul(getFactorial(n1 + n2), getFactorial(n1 + n2 + 1)), modMul(factorialRatio(n1 + n2, n1), modMul(n2 + 1 if n_ends >= 1 else 1, n2 + 2 if n_ends >= 2 else 1))))
                #print(f"n_ends = {n_ends}, n2 = {n2}, n1 = {n1}, n_seated = {n1 + n2 + 1}, factorial ratio = {factorialRatio(n1 + n2, n1)}, ans = {ans}")
                res = modAdd(res, ans)
    return res

# Problem 365
def binomialModuloPrime(
    n: int,
    k: int,
    p: int,
) -> int:
    """
    Calculates n choose k modulo p for non-negative n

    Uses Lucas's theorem
    """
    if n < 0:
        raise ValueError("binomialModuloPrime() only accepts non-negative n")
    if k < 0 or k > n: return 0
    n2, k2 = n, k
    k2 = min(k2, n - k2)
    res = 1
    while k2:
        n2, d_n = divmod(n2, p)
        k2, d_k = divmod(k2, p)
        if d_k > d_n: return 0
        res = (res * math.comb(d_n, d_k)) % p
    return res

def solveCoprimeSimultaneousLinearCongruences(
    congruences: list[tuple[int, int]],
    check_coprime: bool=True,
) -> tuple[int, int]:
    """
    Calculates the general solution to simultaneous congruences
    for which the moduli are pairwise coprime, where the
    simultaneous congruences are of the form:
        x = b (mod m)
    for integers 

    Such a general solution is guaranteed to exist as a single
    congruence modulo the product of the congruence moduli by
    the Chinese remainder theorem, and this function uses the
    standard constructive proof of the Chinese remainder theorem
    to calculate the solution.

    Args:
        Required positional:
        congruences (list[tuple[int, int]]): List whose elements are
                2-tuples representing each of the simultaneous
                congruences, with a 2-tuple's index 0 and index 1
                elements being integers representing the modulus (m
                in the above congruence form example) and value (b in
                the above congruence form example) respectively of
                the corresponding congruence.

        Optional named:
        check_coprime (bool): If True, the moduli of the congruences
                given (i.e. the values in index 0 elements of the
                input argument congruences) are explicitly checked
                as to whether they are pairwise coprime, with a
                ValueError exception raised if this is found not to
                be the case. If False, this explicit check is not
                performed, although if an inconsistency is detected
                that is the result of one or more pairs of moduli not
                being coprime, a ValueError exception will still be
                raised.
            Default: True

    Raises:
        ValueError: Raised if the moduli are found not to be
                pairwise coprime.

    Returns:
    2-tuple of integers (int), representing the solution to the
    simultaneous linear congruences, also given in the form:
        x = b (mod m)
    where the index 0 and index 1 elements are integers representing
    the modulus (m in the above congruence form example) and value
    (b in the above congruence form example) respectively of the
    general solution to the simultaneous linear congruences.
    """

    n_cong = len(congruences)
    if check_coprime:
        for i1 in range(n_cong - 1):
            md1 = congruences[i1][0]
            for i2 in range(i1 + 1, n_cong):
                if gcd(md1, congruences[i2][0]) > 1:
                    raise ValueError("The moduli in congruences must "
                                    "be pairwise coprime.")
    md_cumu = [1] * (n_cong + 1)
    for i in reversed(range(n_cong)):
        md_cumu[i] = md_cumu[i + 1] * congruences[i][0]
    M_curr = 1
    res = 0#[0, 0]
    for i, cong in enumerate(congruences):
        #print(cong)
        M = M_curr * md_cumu[i + 1]
        y = solveLinearCongruence(M, 1, cong[0])
        if y < 0:
            raise ValueError("The moduli in congruences must "
                            "be pairwise coprime.")
        #print(res, cong[1], M, y)
        res = (res + cong[1] * M * y) % md_cumu[0]
        M_curr *= cong[0]
    return (md_cumu[0], res)

def solveSimultaneousLinearCongruences(
    congruences: list[tuple[int, int]],
    ps: Optional[SimplePrimeSieve]=None,
) -> tuple[int, int]:

    if ps is None:
        ps = PrimeSPFsieve()

    congruences2 = []
    free_inds = []
    for i in congruences:
        cong = congruences[i]
        if cong[0] == 1: continue
        for i0 in range(len(congruences2)):
            cong0 = congruences2[i0]
            g = gcd(cong[0], cong0[0])
            if g == 1: continue
            if cong[1] % g != cong0[1] % g:
                return (0, 0)
            g_p_facts = ps.primeFactors(g)
            for p in g_p_facts:
                exps = [0, 0]
                mds = [cong[0], cong0[0]]
                for j in range(2):
                    while True:
                        num2, r = divmod(mds[j], p)
                        if r: break
                        exps[j] += 1
                        mds[j] = num2
                if (exps[0], -cong[0]) > (exps[1], -cong0[0]):
                    congruences2[i0] = (mds[1], cong0[1] % mds[1])
                    if mds[1] == 1:
                        if i0 == len(congruences2) - 1:
                            congruences2.pop()
                            while free_inds and -free_inds[0] == len(congruences2) - 1:
                                free_inds.pop(-1)
                                congruences2.pop()
                        else:
                            heapq.heappush(free_inds, -i0)
                else:
                    cong = (mds[0], cong[1] % mds[0])
                    if cong[0] == 1: break
            else: continue
            break
        else:
            if free_inds:
                congruences2[-heapq.heappop(free_inds)] = cong
            else: congruences2.append(cong)

        while True:
            while free_inds and -free_inds[0] == len(congruences2) - 1:
                free_inds.pop(-1)
                congruences2.pop()
            if not free_inds: break
            congruences2[-heapq.heappop(free_inds)] = congruences2.pop()

    return solveCoprimeSimultaneousLinearCongruences(
        congruences2,
        check_coprime=False,
    )

def binomialModuloPrimeProduct(
    n: int,
    k: int,
    p_list: list[int],
) -> int:
    if len(set(p_list)) != len(p_list):
        raise ValueError("p_list must contain distinct primes")
    congruences = [(p, binomialModuloPrime(n, k, p)) for p in p_list]
    return solveCoprimeSimultaneousLinearCongruences(
        congruences,
        check_coprime=False,
    )[1]

def binomialModuloPrimeProductSum(
    n: int=10 ** 18,
    k: int=10 ** 9,
    n_p: int=3,
    p_min: int=1001,
    p_max: int=4999,
    ps: Optional[SimplePrimeSieve]=None,
) -> int:
    """
    Solution to Project Euler #365
    """
    if ps is None:
        ps = SimplePrimeSieve()
    val_lst = []
    for p in ps.primeGenerator(p_max, p_min):
        val_lst.append((p, binomialModuloPrime(n, k, p)))
    n_val = len(val_lst)

    #congruences = [()] * n_p
    def recur(idx: int, i_min: int, cong_curr: tuple[int, int]) -> int:
        if idx == n_p:
            #print(congruences)
            return cong_curr[1]
        res = 0
        for i in range(i_min, n_val - (n_p - idx) + 1):
            #if not idx:
            #    print(f"i1 = {i} (of {n_val})")
            #congruences[idx] = val_lst[i]
            res += recur(idx + 1, i + 1, solveCoprimeSimultaneousLinearCongruences([cong_curr, val_lst[i]], check_coprime=False))
        return res
    res = 0
    for i in range(n_val - n_p + 1):
        print(f"i1 = {i} (of {n_val - n_p})")
        res += recur(1, i + 1, val_lst[i])
    return res


##############
project_euler_num_range = (351, 400)

def evaluateProjectEulerSolutions351to400(eval_nums: Optional[Set[int]]=None) -> None:
    if not eval_nums:
        eval_nums = set(range(project_euler_num_range[0], project_euler_num_range[1] + 1))
    since0 = time.time()

    if 351 in eval_nums:
        since = time.time()
        res = hiddenPointsInTriangularLatticeHexagon(
            hexagon_side_length=10 ** 8,
            ps=None,
        )
        print(f"Solution to Project Euler #351 = {res}, calculated in {time.time() - since:.4f} seconds")

    if 352 in eval_nums:
        since = time.time()
        res = bloodTestOptimalStrategyMeanTestCountSum(
            n_subjects=10 ** 4,
            p_infected_vals=(.01 * x for x in range(1, 51)),
        )
        print(f"Solution to Project Euler #352 = {res}, calculated in {time.time() - since:.4f} seconds")

    if 353 in eval_nums:
        since = time.time()
        res = calculateMoonPathMinimumRiskMersenneNumberRadiiSum(mersenne_max=15)
        print(f"Solution to Project Euler #353 = {res}, calculated in {time.time() - since:.4f} seconds")

    if 354 in eval_nums:
        since = time.time()
        res = distancesWithExactHoneycombNumberCount(
            honeycomb_number=450,
            dist_sq_max=(5 * 10 ** 11) ** 2,
            ps=None,
        )
        print(f"Solution to Project Euler #354 = {res}, calculated in {time.time() - since:.4f} seconds")

    if 355 in eval_nums:
        since = time.time()
        res = maximalCoprimeSubsetSum(
            num_max=2 * 10 ** 5,
            ps=None,
        )
        print(f"Solution to Project Euler #355 = {res}, calculated in {time.time() - since:.4f} seconds")

    if 356 in eval_nums:
        since = time.time()
        res = specialCubicLargestRootsToPowerFloorSum(
            n_min=1,
            n_max=30,
            exp=987654321,
            res_md=10 ** 8,
        )
        print(f"Solution to Project Euler #356 = {res}, calculated in {time.time() - since:.4f} seconds")

    if 357 in eval_nums:
        since = time.time()
        res = allFactorPairSumsPrimeSum(n_max=10 ** 2)
        print(f"Solution to Project Euler #357 = {res}, calculated in {time.time() - since:.4f} seconds")

    if 358 in eval_nums:
        since = time.time()
        res = cyclicNumbersWithGivenPrefixAndSuffixDigitSums(
            pref_val=137,
            pref_n_dig=11,
            suff_val=56789,
            suff_n_dig=5,
            base=10,
        )
        print(f"Solution to Project Euler #358 = {res}, calculated in {time.time() - since:.4f} seconds")

    if 359 in eval_nums:
        since = time.time()
        res = hilbertNewHotelFactorisationSum(
            f_r_prod=71328803586048,
            ps=None,
            res_md=10 ** 8,
        )
        print(f"Solution to Project Euler #359 = {res}, calculated in {time.time() - since:.4f} seconds")

    if 360 in eval_nums:
        since = time.time()
        res = sphereIntegerPointsManhattanDistanceToOriginSum(
            rad=10 ** 7,
            ps=PrimeSPFsieve(),
        )
        print(f"Solution to Project Euler #360 = {res}, calculated in {time.time() - since:.4f} seconds")

    if 362 in eval_nums:
        since = time.time()
        res = squareFreeFactorsCountSum(
            mn=2,
            mx=10 ** 7,
            ps=PrimeSPFsieve(),
        )
        print(f"Solution to Project Euler #362 = {res}, calculated in {time.time() - since:.4f} seconds")


    if 364 in eval_nums:
        since = time.time()
        res = seatingOrderCount(
            n_seats=10 ** 6,
            ends_free=True,
            res_md=10 ** 8 + 7,
        )
        print(f"Solution to Project Euler #364 = {res}, calculated in {time.time() - since:.4f} seconds")

    if 365 in eval_nums:
        since = time.time()
        res = binomialModuloPrimeProductSum(
            n=10 ** 18,
            k=10 ** 9,
            n_p=3,
            p_min=1001,
            p_max=4999,
            ps=SimplePrimeSieve(),
        )
        print(f"Solution to Project Euler #365 = {res}, calculated in {time.time() - since:.4f} seconds")

    print(f"Total time taken = {time.time() - since0:.4f} seconds")

if __name__ == "__main__":
    eval_nums = {364}
    evaluateProjectEulerSolutions351to400(eval_nums)

#num = (1 << 15) - 1
#print(calculateMoonPathMinimumRisk(num))
"""
for dist_sq in [3, 21, 111_111_111 ** 2]:
    print(dist_sq, honeycombDistanceCount(dist_sq, ps=None))

for honeycomb_number, dist_sq_max in [(6 * 12, 10 ** 7)]:
    ans1 = distancesWithExactHoneycombNumberCountBruteForce(
        honeycomb_number=honeycomb_number,
        dist_sq_max=dist_sq_max,
        ps=None,
    )
    ans2 = distancesWithExactHoneycombNumberCount(
        honeycomb_number=honeycomb_number,
        dist_sq_max=dist_sq_max,
        ps=None,
    )
    print(f"honeycomb number = {honeycomb_number}, maximum squared distance = {dist_sq_max}, brute force solution = {ans1}, calculated solution = {ans2}")
"""
"""
print(distancesWithExactHoneycombNumberCount(
    honeycomb_number=450,
    dist_sq_max=(5 * 10 ** 11) ** 2,
    ps=None,
))
"""
"""
print(
    largestIntegerNotExceedingNWithGivenPrimeFactors(
        33,
        primes={2, 3},
        must_have_all_prime_factors=False,
    )
)
"""
"""
print(cyclicNumbersWithGivenPrefixAndSuffixCount(
    pref_val=137,
    pref_n_dig=11,
    suff_val=56789,
    suff_n_dig=5,
    base=10,
))
"""
"""
print(findCyclicNumbersWithGivenPrefixAndSuffix(
    pref_val=1,
    pref_n_dig=1,
    suff_val=7,
    suff_n_dig=1,
    base=10,
))
"""

#for n in range(1, 21):
#    print(n, specialCubicLargestRoot(n))
"""
n = 1
exp = 987654321
res_md = 10 ** 8
print(specialCubicLargestRootToPowerFloor(
    n=n,
    exp=exp,
    res_md=res_md,
))
"""
"""
res = 1 << (n * exp)
for i, term in zip(range(1, 101), specialCubicLargestRootToPowerSeriesTermsGenerator(n, exp)):
    res += term.numerator / term.denominator
    print(i, term.numerator / term.denominator, term, res)
"""

#for f, r in [(1, 1), (1, 2), (2, 1), (10, 20), (25, 75), (99, 100)]:
#    print(f"P({f}, {r}) = {hilbertNewHotelBruteForce(f, r)}")
#f, r = 10, 1
#print(f"P({f}, {r}) = {hilbertNewHotelBruteForce(f, r)}")
#for f in range(1, 10):
#    print([hilbertNewHotel(f, r) for r in range(1, 10)])
"""
use_ps = True
ps = PrimeSPFsieve() if use_ps else None
for target in range(51):
    print(target, sumOfTwoSquaresSolutionsCountBreakdown(target, ps=ps), sumOfTwoSquaresSolutionsCount(target, ps=ps))
"""