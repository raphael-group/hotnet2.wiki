### Stationary distribution of the random walk with restart for directed, weighted graphs in HotNet2

**Below, we discuss how to compute the unique, non-trivial stationary distribution of the random walk with restart on a directed, weighted graph -- as well as undirected and/or unweighted graphs.  We derive a formula for representing the stationary distribution, and we implement the formula in a clear, efficient way that precludes a so-called transpose error in the stationary distribution.**

Let $G=(V, E, w)$ be a weighted graph.  Let $A = [a_{ij}]$ be a weighted adjacency matrix.  If $G$ is undirected, then we set $a_{ji} = a_{ij} = w(v_i, v_j)$ for $(v_i, v_j) \in E$, and we assume that $G$ is connected.  If $G$ is directed, then we set $a_{ji} = w(v_i, v_j)$ for $(v_i, v_j) \in E$, and we assume that $G$ is strongly connected.  We can relax the assumption that $G$ is strongly connected in the directed case, but we discuss that elsewhere.

We define the *walk matrix* $W=[w_{ij}]$ by $W = AD^{-1}$, i.e.,
$$
w_{ij} = \frac{a_{ij}}{d_j} = \frac{a_{ij}}{\sum_k a_{kj}},
$$
where $d_j = \sum_k a_{kj}$ is the degree of vertex $v_j$ if $G$ is undirected and the out-degree of vertex $v_j$ is $G$ is directed.  We can understand $w_{ij}$ is the probability that a simple random walk will transition from $v_j$ to $v_i$.
We also define the *random walk with restart* on $G$ by
$$
s^{(k+1)} = \beta p + (1-\beta) W s^{(k)},
$$
where $s^{(k)}$ is the distribution of walkers after $k$ steps, $\beta$ is the restart probability, and $p$ is the preference vector.
Under the given assumptions on $G$, the random walk with restart has a unique non-trivial stationary distribution $s$ given by
$$
s = \beta (I - (1-\beta) W)^{-1}p.
$$
If $p = e_i$, where $e_i$ is a standard basis vector, then we define the stochastic matrix $S=[s_{ij}]$ by
$$
S = \beta (I - (1-\beta) W)^{-1},
$$
where $s_{ij}$ is the probability in the stationary distribution, e.g., after an infinite number of steps, that a random walk is at vertex $v_i$ after restarting to vertex $v_j$ each step with probability $\beta$.  Alternatively, by pre-computing $S$, we can efficiently find $s = Sp$ for any $p$.  Even better, by pre-factoring $I - (1-\beta) W$, we can more efficiently find $s$ for any $p$.

We can compute $S$ in various ways.  Below, the Python functions `f`, `g`, and `h` all compute $S$ from $A$ and $\beta$ and require similar amounts of time and memory.  Each function is appropriate for undirected, directed, unweighted, and/or weighted graphs as long as the stationary distribution of the random walk with restart exists.

    In [1]: import numpy as np, numpy.linalg

    In [2]: def f(A, beta):
    ...:     n = len(A)
    ...:     W = np.zeros((n, n))
    ...:     for j in range(n):
    ...:         d_j = float(A[:,j].sum())
    ...:         for i in range(n):
    ...:             W[i,j] = A[i,j]/d_j
    ...:     return beta*np.linalg.inv(np.eye(n)-(1-beta)*W)

    In [3]: def g(A, beta):
    ...:     n = len(A)
    ...:     W = np.zeros((n, n))
    ...:     for j in range(n):
    ...:         W[:,j] = A[:,j]/float(A[:,j].sum())
    ...:     return beta*np.linalg.inv(np.eye(n)-(1-beta)*W)

    In [4]: def h(A, beta):
    ...:     n = len(A)
    ...:     W = A/np.asarray(A.sum(axis=0), dtype=np.float64)
    ...:     return beta*np.linalg.inv(np.eye(n)-(1-beta)*W)

    In [5]: A = np.random.rand(4000, 4000);

    In [6]: beta = 0.15;

    In [7]: S = f(A, beta);

    In [8]: T = g(A, beta);

    In [9]: U = h(A, beta);

    In [10]: np.max(np.abs(S-T))
    Out[10]: 0.0

    In [11]: np.max(np.abs(S-U))
    Out[11]: 5.5511151231257827e-17

    In [12]: %timeit S = f(A, beta)
    1 loops, best of 3: 24.6 s per loop

    In [13]: %timeit T = g(A, beta)
    1 loops, best of 3: 18.9 s per loop

    In [14]: %timeit U = h(A, beta)
    1 loops, best of 3: 18.3 s per loop

We can make several additional remarks about the above code.

* For any reasonable implementation and any reasonably large problem size, the cost of computing $S$ is dominated by the cost of matrix inversion, which is an $O(n^3)$ operation.  The only difference between these functions is the method of computing $W$, but this should only be an $O(n^2)$ operation.
* The NumPy statement `W = A/d` is equivalent to the mathematical operation $W = AD^{-1}$ for $D = \text{diag}(d)$.  We see that `d = A.sum(axis=0)` returns a vector `d`, where `d[j] = A[:,j].sum()`, and we see that `W = A / d` returns a matrix `W`, where `W[:,j] = A[:,j] / d[j]`.
* The NumPy statement `W = (A.T/d).T` is equivalent to the mathematical operation $W = D^{-1}A$ for $D = \text{diag}(d)$.  Therefore, for directed graphs, if we were to define $a_{ij} = 1$ instead of $a_{ji} = 1$ for $(v_i, v_j) \in E$, then could write `W = (A.T / A.sum(axis=1)).T` instead of `W = A/d` to compute the walk matrix correctly.
* Since `A` may have integer-typed entries, we write `float(A[:,j].sum())` instead of `A[:,j].sum()` and `np.asarray(A.sum(axis=0), dtype=np.float64)` instead of `A.sum(axis=0)` to avoid integer division, e.g., $2/3=0$ and $9/2=4$.
* NumPy and SciPy both have linear algebra packages, and most of routines are the same functions with the same code.  However, the performance of the functions can be very different.  For example, using `sp.linalg.inv` instead of `np.linalg.inv` in function `g` reduces the run time of the above example from 18.3 seconds to 14.8 seconds on one of our servers, but the same replacement on a personal laptop *increases* the run time from 3.08 seconds to 7.8 seconds -- these comparisons are for similar operating systems and the same versions of Python, NumPy, and SciPy.  The difference in performance between machines is probably due to clock speed, the use of OpenBLAS/MKL/etc., and the use of multiple cores and/or threads.

We can make a few additional remarks about the stationary distribution of the random walk with restart in the context of HotNet2.  In particular, for undirected, unweighted graphs, HotNet2 currently performs a network permutation test with a connected double-edge swap algorithm that preserves the degree of each vertex.

* For directed, unweighted graphs, it should be relatively easily to implement a strongly connected double-edge swap algorithm that preserves the out-degree of each vertex.
* For undirected, weighted graphs, it is not clear how meaningful the network permutation test would be since it would be impossible, in the general case, to preserve the degree of each vertex.  In that case, the hierarchical version of HotNet2 would be more appropriate.
* For directed, weighted graphs, there seem to be no additional complications beyond the previous remarks.
