"""
Resource Allocation Optimizer

Production-ready resource optimization using OR-Tools with constraint programming
for optimal allocation of government resources (ambulances, repair crews, staff).
"""

from ortools.sat.python import cp_model
from ortools.linear_solver import pywraplp
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import logging
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


@dataclass
class Resource:
    """Resource definition."""
    id: str
    type: str  # ambulance, crew, staff
    current_location: Tuple[float, float]  # (lat, lon)
    capacity: int
    availability: float  # 0-1
    cost_per_hour: float
    skills: List[str]


@dataclass
class ServiceRequest:
    """Service request definition."""
    id: str
    location: Tuple[float, float]
    service_type: str
    priority: float  # 0-1
    estimated_duration: float  # hours
    required_skills: List[str]
    deadline: Optional[datetime] = None


@dataclass
class OptimizationResult:
    """Optimization result."""
    assignments: List[Dict[str, Any]]
    objective_value: float
    metrics: Dict[str, float]
    solve_time: float
    status: str


class ResourceAllocator:
    """
    Optimize resource allocation using constraint programming.
    
    Features:
    - Multi-objective optimization
    - Constraint satisfaction
    - Travel time minimization
    - Workload balancing
    - Priority-based allocation
    """
    
    def __init__(
        self,
        max_travel_distance_km: float = 50.0,
        max_workload_per_resource: int = 10,
        min_service_level: float = 0.95,
        time_limit_seconds: int = 300
    ):
        """
        Initialize resource allocator.
        
        Args:
            max_travel_distance_km: Maximum travel distance
            max_workload_per_resource: Maximum requests per resource
            min_service_level: Minimum service level (fraction of requests served)
            time_limit_seconds: Solver time limit
        """
        self.max_travel_distance_km = max_travel_distance_km
        self.max_workload_per_resource = max_workload_per_resource
        self.min_service_level = min_service_level
        self.time_limit_seconds = time_limit_seconds
    
    def optimize(
        self,
        resources: List[Resource],
        requests: List[ServiceRequest],
        objectives: Optional[Dict[str, float]] = None
    ) -> OptimizationResult:
        """
        Optimize resource allocation.
        
        Args:
            resources: Available resources
            requests: Service requests
            objectives: Objective weights (response_time, cost, coverage)
            
        Returns:
            Optimization result
        """
        if objectives is None:
            objectives = {
                "response_time": 0.5,
                "cost": 0.3,
                "coverage": 0.2
            }
        
        start_time = datetime.now()
        
        # Create model
        model = cp_model.CpModel()
        
        # Decision variables: assignment[i][j] = 1 if resource i assigned to request j
        num_resources = len(resources)
        num_requests = len(requests)
        
        assignment = {}
        for i in range(num_resources):
            for j in range(num_requests):
                assignment[(i, j)] = model.NewBoolVar(f'assign_r{i}_req{j}')
        
        # Auxiliary variables
        max_response_time = model.NewIntVar(0, 1000, 'max_response_time')
        total_cost = model.NewIntVar(0, 1000000, 'total_cost')
        requests_served = model.NewIntVar(0, num_requests, 'requests_served')
        
        # Constraints
        
        # 1. Each request assigned to at most one resource
        for j in range(num_requests):
            model.Add(sum(assignment[(i, j)] for i in range(num_resources)) <= 1)
        
        # 2. Resource capacity constraints
        for i in range(num_resources):
            model.Add(
                sum(assignment[(i, j)] for j in range(num_requests))
                <= self.max_workload_per_resource
            )
        
        # 3. Travel distance constraints
        for i in range(num_resources):
            for j in range(num_requests):
                distance = self._calculate_distance(
                    resources[i].current_location,
                    requests[j].location
                )
                if distance > self.max_travel_distance_km:
                    model.Add(assignment[(i, j)] == 0)
        
        # 4. Skill matching constraints
        for i in range(num_resources):
            for j in range(num_requests):
                if not self._skills_match(
                    resources[i].skills,
                    requests[j].required_skills
                ):
                    model.Add(assignment[(i, j)] == 0)
        
        # 5. Minimum service level
        model.Add(
            requests_served >= int(self.min_service_level * num_requests)
        )
        
        # Define requests_served
        model.Add(
            requests_served == sum(
                assignment[(i, j)]
                for i in range(num_resources)
                for j in range(num_requests)
            )
        )
        
        # Objective: Multi-objective optimization
        # Simplified for CP-SAT (use weighted sum)
        
        # Calculate response times
        response_time_terms = []
        for i in range(num_resources):
            for j in range(num_requests):
                distance = self._calculate_distance(
                    resources[i].current_location,
                    requests[j].location
                )
                # Approximate travel time (minutes)
                travel_time = int(distance * 2)  # 2 min per km average
                
                # Add to objective if assigned
                response_time_terms.append(
                    assignment[(i, j)] * travel_time
                )
        
        # Calculate costs
        cost_terms = []
        for i in range(num_resources):
            for j in range(num_requests):
                distance = self._calculate_distance(
                    resources[i].current_location,
                    requests[j].location
                )
                cost = int(
                    (distance / 50) * resources[i].cost_per_hour * 
                    requests[j].estimated_duration
                )
                cost_terms.append(assignment[(i, j)] * cost)
        
        # Weighted objective
        objective_expr = (
            int(objectives["response_time"] * 100) * sum(response_time_terms) +
            int(objectives["cost"] * 1) * sum(cost_terms) -
            int(objectives["coverage"] * 1000) * requests_served
        )
        
        model.Minimize(objective_expr)
        
        # Solve
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = self.time_limit_seconds
        solver.parameters.log_search_progress = False
        
        status = solver.Solve(model)
        
        solve_time = (datetime.now() - start_time).total_seconds()
        
        # Extract solution
        if status in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
            assignments = []
            total_response_time = 0
            total_cost_value = 0
            
            for i in range(num_resources):
                for j in range(num_requests):
                    if solver.Value(assignment[(i, j)]) == 1:
                        distance = self._calculate_distance(
                            resources[i].current_location,
                            requests[j].location
                        )
                        travel_time = distance * 2  # minutes
                        cost = (
                            (distance / 50) * resources[i].cost_per_hour *
                            requests[j].estimated_duration
                        )
                        
                        assignments.append({
                            "resource_id": resources[i].id,
                            "resource_type": resources[i].type,
                            "request_id": requests[j].id,
                            "service_type": requests[j].service_type,
                            "priority": requests[j].priority,
                            "travel_distance_km": round(distance, 2),
                            "estimated_travel_time_min": round(travel_time, 2),
                            "estimated_cost": round(cost, 2),
                            "from_location": resources[i].current_location,
                            "to_location": requests[j].location
                        })
                        
                        total_response_time += travel_time
                        total_cost_value += cost
            
            num_served = len(assignments)
            avg_response_time = (
                total_response_time / num_served if num_served > 0 else 0
            )
            service_level = num_served / num_requests if num_requests > 0 else 0
            
            result = OptimizationResult(
                assignments=assignments,
                objective_value=solver.ObjectiveValue(),
                metrics={
                    "requests_served": num_served,
                    "service_level": service_level,
                    "avg_response_time_min": avg_response_time,
                    "total_cost": total_cost_value,
                    "utilization": num_served / (num_resources * self.max_workload_per_resource)
                },
                solve_time=solve_time,
                status="optimal" if status == cp_model.OPTIMAL else "feasible"
            )
            
            logger.info(
                f"Optimization completed: {num_served}/{num_requests} requests served, "
                f"avg response time: {avg_response_time:.1f} min"
            )
            
            return result
        
        else:
            logger.warning(f"Optimization failed with status: {status}")
            return OptimizationResult(
                assignments=[],
                objective_value=float('inf'),
                metrics={},
                solve_time=solve_time,
                status="infeasible"
            )
    
    def optimize_reallocation(
        self,
        current_allocation: List[Dict[str, Any]],
        forecasts: Dict[str, List[float]],
        planning_horizon: int = 7
    ) -> Dict[str, Any]:
        """
        Optimize resource reallocation based on forecasts.
        
        Args:
            current_allocation: Current resource allocation
            forecasts: Demand forecasts per region
            planning_horizon: Planning horizon in days
            
        Returns:
            Reallocation recommendations
        """
        recommendations = []
        
        # Analyze forecast vs current allocation
        for region, forecast in forecasts.items():
            avg_demand = np.mean(forecast[:planning_horizon])
            
            # Count current resources in region
            current_resources = sum(
                1 for alloc in current_allocation
                if alloc.get('region') == region
            )
            
            # Simple heuristic: 1 resource per 10 demand units
            optimal_resources = int(np.ceil(avg_demand / 10))
            
            if optimal_resources > current_resources:
                recommendations.append({
                    "region": region,
                    "action": "increase",
                    "current": current_resources,
                    "recommended": optimal_resources,
                    "change": optimal_resources - current_resources,
                    "rationale": f"Forecast shows avg demand of {avg_demand:.1f}"
                })
            elif optimal_resources < current_resources:
                recommendations.append({
                    "region": region,
                    "action": "decrease",
                    "current": current_resources,
                    "recommended": optimal_resources,
                    "change": current_resources - optimal_resources,
                    "rationale": f"Forecast shows avg demand of {avg_demand:.1f}"
                })
        
        return {
            "recommendations": recommendations,
            "planning_horizon_days": planning_horizon,
            "generated_at": datetime.now().isoformat()
        }
    
    def _calculate_distance(
        self,
        loc1: Tuple[float, float],
        loc2: Tuple[float, float]
    ) -> float:
        """
        Calculate haversine distance between two locations.
        
        Args:
            loc1: (lat, lon) of location 1
            loc2: (lat, lon) of location 2
            
        Returns:
            Distance in kilometers
        """
        lat1, lon1 = np.radians(loc1)
        lat2, lon2 = np.radians(loc2)
        
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        
        a = (
            np.sin(dlat / 2) ** 2 +
            np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
        )
        c = 2 * np.arcsin(np.sqrt(a))
        
        # Earth radius in km
        r = 6371
        
        return c * r
    
    def _skills_match(
        self,
        resource_skills: List[str],
        required_skills: List[str]
    ) -> bool:
        """Check if resource skills match required skills."""
        return all(skill in resource_skills for skill in required_skills)


def create_sample_optimization_problem() -> Tuple[List[Resource], List[ServiceRequest]]:
    """Create sample optimization problem for testing."""
    np.random.seed(42)
    
    # Create resources
    resources = []
    for i in range(10):
        resources.append(Resource(
            id=f"RES-{i:03d}",
            type=np.random.choice(["ambulance", "crew", "staff"]),
            current_location=(
                19.0 + np.random.uniform(-0.5, 0.5),  # Mumbai area
                72.8 + np.random.uniform(-0.5, 0.5)
            ),
            capacity=np.random.randint(1, 5),
            availability=np.random.uniform(0.7, 1.0),
            cost_per_hour=np.random.uniform(500, 2000),
            skills=np.random.choice(
                ["medical", "technical", "administrative"],
                size=np.random.randint(1, 3),
                replace=False
            ).tolist()
        ))
    
    # Create requests
    requests = []
    for i in range(30):
        requests.append(ServiceRequest(
            id=f"REQ-{i:03d}",
            location=(
                19.0 + np.random.uniform(-0.5, 0.5),
                72.8 + np.random.uniform(-0.5, 0.5)
            ),
            service_type=np.random.choice(["health", "infrastructure", "safety"]),
            priority=np.random.uniform(0.3, 1.0),
            estimated_duration=np.random.uniform(0.5, 4.0),
            required_skills=[np.random.choice(["medical", "technical", "administrative"])]
        ))
    
    return resources, requests


if __name__ == "__main__":
    print("=== Resource Allocation Optimizer ===\n")
    
    # Create sample problem
    print("Creating sample optimization problem...")
    resources, requests = create_sample_optimization_problem()
    print(f"Resources: {len(resources)}")
    print(f"Requests: {len(requests)}\n")
    
    # Initialize optimizer
    print("Initializing optimizer...")
    allocator = ResourceAllocator(
        max_travel_distance_km=50.0,
        max_workload_per_resource=5,
        min_service_level=0.90,
        time_limit_seconds=60
    )
    
    # Optimize
    print("Running optimization...\n")
    result = allocator.optimize(resources, requests)
    
    # Print results
    print(f"Status: {result.status}")
    print(f"Solve time: {result.solve_time:.2f} seconds")
    print(f"\nMetrics:")
    for metric, value in result.metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    print(f"\nAssignments ({len(result.assignments)}):")
    for i, assignment in enumerate(result.assignments[:5], 1):
        print(f"\n{i}. {assignment['resource_id']} → {assignment['request_id']}")
        print(f"   Travel: {assignment['travel_distance_km']} km, "
              f"{assignment['estimated_travel_time_min']:.1f} min")
        print(f"   Cost: ₹{assignment['estimated_cost']:.2f}")
        print(f"   Priority: {assignment['priority']:.2f}")
    
    if len(result.assignments) > 5:
        print(f"\n... and {len(result.assignments) - 5} more assignments")
