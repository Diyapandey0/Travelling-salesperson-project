#!/usr/bin/python3

from which_pyqt import PYQT_VER
if PYQT_VER == 'PYQT5':
	from PyQt5.QtCore import QLineF, QPointF
elif PYQT_VER == 'PYQT4':
	from PyQt4.QtCore import QLineF, QPointF
else:
	raise Exception('Unsupported Version of PyQt: {}'.format(PYQT_VER))

import time
import numpy as np
from TSPClasses import *
import heapq
import itertools
import math


# one node in the search tree — stores matrix, bound, and path so far
class SearchState:
	def __init__(self, matrix, bound, path):
		self.matrix = matrix
		self.bound  = bound
		self.path   = path

	# we subtract depth from bound so deeper nodes get explored first
	def __lt__(self, other):
		self_score  = self.bound  - (len(self.path)  * 100)
		other_score = other.bound - (len(other.path) * 100)
		return self_score < other_score


class TSPSolver:
	def __init__( self, gui_view ):
		self._scenario = None

	def setupWithScenario( self, scenario ):
		self._scenario = scenario


	''' <summary>
		This is the entry point for the default solver
		which just finds a valid random tour.  Note this could be used to find your
		initial BSSF.
		</summary>
		<returns>results dictionary for GUI that contains three ints: cost of solution, 
		time spent to find solution, number of permutations tried during search, the 
		solution found, and three null values for fields not used for this 
		algorithm</returns> 
	'''
	def defaultRandomTour( self, time_allowance=60.0 ):
		results = {}
		cities = self._scenario.getCities()
		ncities = len(cities)
		foundTour = False
		count = 0
		bssf = None
		start_time = time.time()
		while not foundTour and time.time()-start_time < time_allowance:
			# create a random permutation
			perm = np.random.permutation( ncities )
			route = []
			# Now build the route using the random permutation
			for i in range( ncities ):
				route.append( cities[ perm[i] ] )
			bssf = TSPSolution(route)
			count += 1
			if bssf.cost < np.inf:
				# Found a valid route
				foundTour = True
		end_time = time.time()
		results['cost'] = bssf.cost if foundTour else math.inf
		results['time'] = end_time - start_time
		results['count'] = count
		results['soln'] = bssf
		results['max'] = None
		results['total'] = None
		results['pruned'] = None
		return results


	''' <summary>
		This is the entry point for the greedy solver.
		Tries each city as a starting point, always picks the cheapest
		edge to an unvisited city, returns the best tour found.
		</summary>
		<returns>results dictionary for GUI that contains three ints: cost of best solution, 
		time spent to find best solution, total number of solutions found, the best
		solution found, and three null values for fields not used for this 
		algorithm</returns> 
	'''
	def greedy( self, time_allowance=60.0 ):
		results    = {}
		cities     = self._scenario.getCities()
		n          = len(cities)
		start_time = time.time()
		best_sol   = None
		count      = 0

		# try starting from every city
		for home in range(n):
			if time.time() - start_time >= time_allowance:
				break

			tour    = [home]
			seen    = {home}
			stuck   = False

			# keep adding the nearest unvisited city
			while len(tour) < n:
				last      = tour[-1]
				go_next   = -1
				go_cost   = np.inf

				for c in range(n):
					if c not in seen:
						d = cities[last].costTo(cities[c])
						if d < go_cost:
							go_cost = d
							go_next = c

				if go_next == -1 or go_cost == np.inf:
					stuck = True
					break

				tour.append(go_next)
				seen.add(go_next)

			if stuck:
				continue

			# must be able to return home
			if cities[tour[-1]].costTo(cities[home]) == np.inf:
				continue

			sol = TSPSolution([cities[i] for i in tour])
			if sol.cost < np.inf:
				count += 1
				if best_sol is None or sol.cost < best_sol.cost:
					best_sol = sol

		results['cost']   = best_sol.cost if best_sol else math.inf
		results['time']   = time.time() - start_time
		results['count']  = count
		results['soln']   = best_sol
		results['max']    = None
		results['total']  = None
		results['pruned'] = None
		return results


	# subtract row and column minimums from matrix, return total cost subtracted
	def _reduce( self, mat ):
		n     = mat.shape[0]
		total = 0.0
		for r in range(n):
			mn = np.min(mat[r])
			if mn == np.inf or mn == 0.0:
				continue
			mat[r] -= mn
			total   += mn
		for c in range(n):
			mn = np.min(mat[:, c])
			if mn == np.inf or mn == 0.0:
				continue
			mat[:, c] -= mn
			total      += mn
		return total


	# build n x n cost matrix from cities and reduce it
	def _startMatrix( self, cities ):
		n   = len(cities)
		mat = np.full((n, n), np.inf, dtype=float)
		for i in range(n):
			for j in range(n):
				if i != j:
					mat[i][j] = cities[i].costTo(cities[j])
		cost = self._reduce(mat)
		return mat, cost


	# take a state and add one more city to the tour, return new child state
	def _addCity( self, state, next_city ):
		from_city = state.path[-1]
		edge      = state.matrix[from_city][next_city]

		if edge == np.inf:
			return None

		child_bound  = state.bound + edge
		child_matrix = state.matrix.copy()

		# lock in this edge: remove row and column
		child_matrix[from_city, :] = np.inf
		child_matrix[:, next_city] = np.inf

		# prevent going back to start before visiting all cities
		if len(state.path) > 1:
			child_matrix[next_city][state.path[0]] = np.inf

		# reduce child matrix
		child_bound += self._reduce(child_matrix)
		child_path   = state.path + [next_city]

		return SearchState(child_matrix, child_bound, child_path)


	''' <summary>
		This is the entry point for the branch-and-bound algorithm.
		Uses reduced cost matrix as bounding function. Priority queue
		favors deeper nodes by subtracting depth from bound score.
		Seeds BSSF with greedy solution first.
		</summary>
		<returns>results dictionary for GUI that contains three ints: cost of best solution, 
		time spent to find best solution, total number solutions found during search (does
		not include the initial BSSF), the best solution found, and three more ints: 
		max queue size, total number of states created, and number of pruned states.</returns> 
	'''
	def branchAndBound( self, time_allowance=60.0 ):
		results    = {}
		cities     = self._scenario.getCities()
		n          = len(cities)
		start_time = time.time()

		total_made   = 0
		total_pruned = 0
		max_q        = 0
		improvements = 0

		# get initial BSSF from greedy
		g         = self.greedy(time_allowance=max(1.0, time_allowance * 0.10))
		bssf      = g['soln']
		bssf_cost = bssf.cost if bssf else np.inf

		# set up the root node
		root_mat, root_cost = self._startMatrix(cities)
		root = SearchState(root_mat, root_cost, [0])
		total_made += 1

		if root.bound >= bssf_cost:
			results['cost']   = bssf_cost
			results['time']   = time.time() - start_time
			results['count']  = improvements
			results['soln']   = bssf
			results['max']    = 1
			results['total']  = total_made
			results['pruned'] = 1
			return results

		pq = [root]

		while pq and (time.time() - start_time) < time_allowance:

			if len(pq) > max_q:
				max_q = len(pq)

			node = heapq.heappop(pq)

			# skip if no longer promising
			if node.bound >= bssf_cost:
				total_pruned += 1
				continue

			# complete tour — check if it beats BSSF
			if len(node.path) == n:
				back = cities[node.path[-1]].costTo(cities[node.path[0]])
				if back < np.inf:
					final_cost = node.bound + back
					if final_cost < bssf_cost:
						bssf         = TSPSolution([cities[i] for i in node.path])
						bssf_cost    = bssf.cost
						improvements += 1
						# clean out states that cant beat new bssf
						pq = [s for s in pq if s.bound < bssf_cost]
						heapq.heapify(pq)
				continue

			# try adding each unvisited city
			been_to = set(node.path)
			for city in range(n):
				if city in been_to:
					continue

				child = self._addCity(node, city)
				total_made += 1

				if child is None or child.bound >= bssf_cost:
					total_pruned += 1
					continue

				heapq.heappush(pq, child)

		total_pruned += len(pq)

		results['cost']   = bssf_cost
		results['time']   = time.time() - start_time
		results['count']  = improvements
		results['soln']   = bssf
		results['max']    = max_q
		results['total']  = total_made
		results['pruned'] = total_pruned
		return results


	''' <summary>
		This is the entry point for the algorithm you'll write for your group project.
		</summary>
		<returns>results dictionary for GUI that contains three ints: cost of best solution, 
		time spent to find best solution, total number of solutions found during search, the 
		best solution found.  You may use the other three field however you like.
		algorithm</returns> 
	'''
	def fancy( self, time_allowance=60.0 ):
		pass