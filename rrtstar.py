import math
import random
import time
import matplotlib.pyplot as plt
import matplotlib.patches as patches

class RRTStar:
    def __init__(self, start, goal, map_dim, max_iter=2000, step_size=0.1, goal_sample_rate=0.1, search_radius=2.0):
        self.start = start
        self.goal = goal
        self.map_dim = map_dim
        self.max_iter = max_iter
        self.step_size = step_size
        self.goal_sample_rate = goal_sample_rate
        self.search_radius = search_radius
        self.nodes = [start]
        self.parent = {start: None}
        self.cost = {start: 0}
        self.obstacles = [((3, 3), 0.5), ((6, 5),0.5), ((4,5),1),((6, 8),0.5),((8, 6),0.5),((1,2),0.5),((5,3),0.5)]
        

    

    def is_collision(self, from_node, to_node):
        for (obs_x, obs_y), radius in self.obstacles:
            px , py = to_node[0] - from_node[0], to_node[1] - from_node[1]
            norm = px ** 2 + py**2
            if norm == 0:
                return False
            u =((obs_x - from_node[0]) * px +(obs_y - from_node[1]) * py) /float(norm)
            u = max(0, min(1, u))
            x = from_node[0] + u * px
            y = from_node[1] + u * py
            dx = x -obs_x
            dy = y -obs_y
            dist = math.sqrt(dx**2 + dy**2)
            if dist <= radius:
                return True
            # 직선과 원 충돌 체크 (유클리드 거리 활용)
            # 충돌하면 True 반환
        return False # 충돌 없으면 False

    def distance(self, p1, p2):
        return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

    def sample(self):
        if random.random() < self.goal_sample_rate:
            return self.goal
        else:
            return (random.uniform(0, self.map_dim[0]), random.uniform(0, self.map_dim[1]))

    def nearest(self, point):
        nearest_node = min(self.nodes, key=lambda node: self.distance(node, point))
        return nearest_node

    def steer(self, from_node, to_point):
        dist = self.distance(from_node, to_point)
        if dist < self.step_size:
            return to_point
        else:
            theta = math.atan2(to_point[1] - from_node[1], to_point[0] - from_node[0])
            new_point = (from_node[0] + self.step_size * math.cos(theta), from_node[1] + self.step_size * math.sin(theta))
            return new_point

    def near_nodes(self, new_node):
        near_nodes = [node for node in self.nodes if self.distance(node, new_node) < self.search_radius]
        return near_nodes

    def reroute(self, new_node, near_nodes):
        min_cost = self.cost[new_node]
        min_node = self.parent[new_node]
        for near_node in near_nodes:
            if not self.is_collision(near_node, new_node):
                new_cost = self.cost[near_node] + self.distance(near_node, new_node)
                if new_cost < min_cost:
                    min_cost = new_cost
                    min_node = near_node
        self.parent[new_node] = min_node
        self.cost[new_node] = min_cost

        for near_node in near_nodes:
            if not self.is_collision(new_node, near_node):
                if self.cost[near_node] > self.cost[new_node] + self.distance(new_node, near_node):
                    self.parent[near_node] = new_node
                    self.cost[near_node] = self.cost[new_node] + self.distance(new_node, near_node)

    def build_rrt_star(self):
        start_time = time.time()
        for _ in range(self.max_iter):
            sample_point = self.sample()
            nearest_node = self.nearest(sample_point)
            new_node = self.steer(nearest_node, sample_point)
            if new_node not in self.nodes:
                if not self.is_collision(nearest_node, new_node):
                    self.nodes.append(new_node)
                    self.parent[new_node] = nearest_node
                    self.cost[new_node] = self.cost[nearest_node] + self.distance(nearest_node, new_node)
                    near_nodes =self.near_nodes(new_node)
                    self.reroute(new_node, near_nodes)

            if self.distance(new_node, self.goal) < self.step_size:
                if not self.is_collision(new_node, self.goal):
                    self.parent[self.goal] = new_node
                    self.cost[self.goal] = self.cost[new_node] + self.distance(new_node, self.goal)
                    self.nodes.append(self.goal)
                    break
        self.runtime = time.time() - start_time

    def get_path(self):
        if self.goal not in self.parent:
            return []
        path = []
        node = self.goal
        while node is not None:
            path.append(node)
            node = self.parent[node]
        return path[::-1]

    def get_cost(self):
        return self.cost.get(self.goal, float('inf'))

    def get_num_nodes(self):
        return len(self.nodes)

    def get_memory_usage(self):
        node_mem = len(self.nodes) * 16
        dict_mem = len(self.parent) * 40 + len(self.cost) * 40
        total_mem_bytes = node_mem + dict_mem
        return total_mem_bytes / 1024

# 시각화 함수
def visualize_rrt_star(rrt_star):
    nodes = rrt_star.nodes
    parent = rrt_star.parent
    path = rrt_star.get_path()

    plt.figure(figsize=(8, 8))
    plt.title('RRT* Path Planning')
    plt.xlim(0, rrt_star.map_dim[0])
    plt.ylim(0, rrt_star.map_dim[1])

    for node in nodes:
        if parent[node] is not None:
            plt.plot([node[0], parent[node][0]], [node[1], parent[node][1]], 'g-', linewidth=0.5)

    x_nodes = [node[0] for node in nodes]
    y_nodes = [node[1] for node in nodes]
    plt.scatter(x_nodes, y_nodes, c='blue', s=5, label='Nodes')

    if path:
        x_path = [p[0] for p in path]
        y_path = [p[1] for p in path]
        plt.plot(x_path, y_path, 'r-', linewidth=2, label='Path')

    ax = plt.gca()
    for (obs_x, obs_y), radius in rrt_star.obstacles:  # self -> rrt_star 로 수정
        circle = patches.Circle((obs_x, obs_y), radius, color='gray', alpha=0.5)
        ax.add_patch(circle)

    plt.scatter([rrt_star.start[0]], [rrt_star.start[1]], c='red', s=50, marker='o', label='Start')
    plt.scatter([rrt_star.goal[0]], [rrt_star.goal[1]], c='purple', s=50, marker='X', label='Goal')

    plt.legend()
    plt.grid(True)
    plt.show()


# 실행 및 출력, 시각화 통합
if __name__ == "__main__":
    start = (0, 0)
    goal = (9, 9)
    map_dim = (10, 10)
    rrt_star = RRTStar(start, goal, map_dim, max_iter=1000, step_size=0.5)

    rrt_star.build_rrt_star()

    print("Path:", rrt_star.get_path())
    print("Path cost:", rrt_star.get_cost())
    print("Node count:", rrt_star.get_num_nodes())
    print("Memory usage (KB):", rrt_star.get_memory_usage())
    print("Execution time (sec):", rrt_star.runtime)

    visualize_rrt_star(rrt_star)
