"""
This program uses Breadth-First Search (BFS) to find the shortest path
(fewest flight connections) between any two cities in an air-route network.
"""

import csv
import sys
from collections import deque

# Data Structures

class Node:
    
    def __init__(self, state, parent, action):
        self.state = state      
        self.parent = parent    
        self.action = action    


class QueueFrontier:
    """
    A FIFO frontier — drives Breadth-First Search (BFS).
    BFS always finds the shortest path in an unweighted graph.
    """
    def __init__(self):
        self.frontier = deque()

    def add(self, node):
        self.frontier.append(node)

    def contains_state(self, state):
        return any(n.state == state for n in self.frontier)

    def empty(self):
        return len(self.frontier) == 0

    def remove(self):
        if self.empty():
            raise Exception("Frontier is empty")
        return self.frontier.popleft()   # FIFO — shortest paths first


# Global Data Stores

names = {}
cities = {}
airlines = {}



# Data Loading

def load_data():
    """
    Load cities, flights, and airlines from CSV files inside `directory`.
    Populates the global dictionaries: names, cities, airlines.
    """
    # Load cities
    with open("cities.csv", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            city_id      = row["city_id"].strip()
            city_name    = row["city_name"].strip()
            country      = row["country"].strip()

            cities[city_id] = {
                "name":    city_name,
                "country": country,
                "flights": set()   
            }

            # Map lowercase name, set of city_ids to handle duplicate names
            key = city_name.lower()
            if key not in names:
                names[key] = set()
            names[key].add(city_id)

    # Load airlines
    with open("airlines.csv", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            airlines[row["airline_id"].strip()] = row["airline_name"].strip()

    #Load flights
    with open("flights.csv", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            flight_id   = row["flight_id"].strip()
            source      = row["source_city_id"].strip()
            destination = row["destination_city_id"].strip()

            if source in cities:
                cities[source]["flights"].add((flight_id, destination))


# Core Functions

def neighbors_for_city(city_id):
    """
    Return the set of (flight_id, city_id) pairs for all cities
    directly reachable from `city_id` via a single flight.
    """
    if city_id not in cities:
        return set()
    return cities[city_id]["flights"]


def shortest_path(source, target):
    """
    Find the shortest path (fewest hops) from `source` to `target`
    using Breadth-First Search.
    """
    # Edge case: already there
    if source == target:
        return []

    # Initialise BFS with the source node
    start = Node(state=source, parent=None, action=None)
    frontier = QueueFrontier()
    frontier.add(start)

    # Track explored city_ids to avoid revisiting
    explored = set()

    while True:
        if frontier.empty():
            return None   # No path exists

        node = frontier.remove()

        # Mark as explored
        explored.add(node.state)

        # Expand neighbours
        for flight_id, city_id in neighbors_for_city(node.state):
            if city_id not in explored and not frontier.contains_state(city_id):

                child = Node(state=city_id, parent=node, action=(flight_id, city_id))

                # Goal check on insertion 
                if city_id == target:
                    return _reconstruct_path(child)

                frontier.add(child)


def _reconstruct_path(node):
    """
    Walk back up the parent chain to reconstruct the (flight_id, city_id)
    sequence from source to target.
    """
    path = []
    while node.action is not None:
        path.append(node.action)
        node = node.parent
    path.reverse()
    return path


# User Interface Helpers

def resolve_city(prompt):
    """
    Prompt the user to enter a city name, then resolve it to a city_id.
    Handles ambiguous names by asking
    the user to choose.
    """
    while True:
        name = input(f"City: ").strip()
        key  = name.lower()

        if key not in names:
            print(f'City "{name}" not found. Please try again.\n')
            continue

        candidates = list(names[key])

        if len(candidates) == 1:
            cid = candidates[0]
            return cid, cities[cid]["name"]

        # Multiple cities share the same name — ask user to pick one
        print(f'Multiple cities found for "{name}":')
        for i, cid in enumerate(candidates, 1):
            print(f"    {i}. {cities[cid]['name']}, {cities[cid]['country']} (id={cid})")
        choice = input("  Enter number: ").strip()
        try:
            cid = candidates[int(choice) - 1]
            return cid, cities[cid]["name"]
        except (ValueError, IndexError):
            print("Invalid choice. Please try again.\n")


# Main

def main():
    print("Loading data...")
    load_data()
    print("Data loaded.")
    print()

    # Get source and target cities from the user
    source_id, source_name = resolve_city("Source city")
    target_id, target_name = resolve_city("Target city")
    print()

    if source_id == target_id:
        print("Source and destination are the same city.")
        return

    # Run BFS
    path = shortest_path(source_id, target_id)

    if path is None:
        print(f"No flight path found between {source_name} and {target_name}.")
        return

    #Display results 
    print(f"{len(path)} flight connection{'s' if len(path) != 1 else ''}.")

    current_name = source_name
    for step, (flight_id, city_id) in enumerate(path, 1):
        next_name = cities[city_id]["name"]
        print(f"{step}: {current_name} to {next_name}")
        current_name = next_name


if __name__ == "__main__":
    main()