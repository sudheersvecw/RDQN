import numpy as np
from .fog_node import FogNode

class FogEnvironment:
    def __init__(self, num_nodes=6, num_vms_per_node=10, rl_agent=None):
        self.num_nodes = num_nodes
        self.num_vms_per_node = num_vms_per_node
        self.fog_nodes = [FogNode(id=i, num_vms=num_vms_per_node) for i in range(num_nodes)]
        self.tasks = []
        self.agent = rl_agent
        # Metrics & logs
        self.makespan_history = []
        self.energy_consumption_history = []
        self.reliability_history = []
        self.scalability_history = []
        self.fault_tolerance_history = []
        self.job_assignments = []

    def add_task(self, task):
        self.tasks.append(task)

    def get_state(self, task):
        state = []
        for node in self.fog_nodes:
            for vm_state in node.get_real_time_parameters():
                state.extend(vm_state)
        state.append(task.size)
        state.append(task.priority)
        return np.array(state).flatten()

    def step(self, action, task):
        node_id = action // self.num_vms_per_node
        vm_id = action % self.num_vms_per_node
        vm = self.fog_nodes[node_id].vms[vm_id]
        vm.execute_task(task)
        self.job_assignments.append((task.id, node_id))
        reward = -(vm.cpu_usage + vm.memory_usage + vm.bandwidth_usage) / 300.0
        reward += task.priority * 10.0
        next_state = self.get_state(task)
        done = len(self.tasks) == 0
        return next_state, reward, done

    def evaluate_metrics(self):
        total_cpu = total_mem = total_bw = total_tasks = 0
        for node in self.fog_nodes:
            for vm in node.vms:
                total_cpu += vm.cpu_usage
                total_mem += vm.memory_usage
                total_bw += vm.bandwidth_usage
                total_tasks += len(vm.task_queue)

        self.makespan = 0
        for node in self.fog_nodes:
            self.makespan = max(self.makespan, max(len(vm.task_queue) for vm in node.vms))

        if total_tasks > 0:
            self.energy_consumption = (total_cpu + total_mem + total_bw) / (300.0 * total_tasks)
            avg_res = (total_cpu + total_mem + total_bw) / (3.0 * total_tasks)
            self.reliability = 1.0 / (1.0 + avg_res)
        else:
            self.energy_consumption = 0.0
            self.reliability = 1.0

        self.scalability = total_tasks / len(self.tasks) if len(self.tasks) > 0 else 1.0

        usage = [vm.cpu_usage + vm.memory_usage + vm.bandwidth_usage
                 for node in self.fog_nodes for vm in node.vms]
        var = np.var(usage) if len(usage) > 1 else 0.0
        self.fault_tolerance = 1.0 / (1.0 + var) if var > 0 else 1.0

        self.makespan_history.append(self.makespan)
        self.energy_consumption_history.append(self.energy_consumption)
        self.reliability_history.append(self.reliability)
        self.scalability_history.append(self.scalability)
        self.fault_tolerance_history.append(self.fault_tolerance)
