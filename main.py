import argparse
from utils.dataset import load_dataset
from env.task import Task
from agents.size_agent import SizeAgent
from agents.urgency_agent import UrgencyAgent
from agents.resource_agent import ResourceDemandAgent
from rl.rainbow_dqn import RainbowDQNAgent
from env.environment import FogEnvironment
from utils.plotting import plot_priorities, plot_assignments

def build_multi_agent():
    return {
        "size_agent": SizeAgent(),
        "urgency_agent": UrgencyAgent(),
        "resource_demand_agent": ResourceDemandAgent()
    }

def compute_priorities(tasks, agents):
    size_ps, urg_ps, res_ps, final_ps = [], [], [], []
    for t in tasks:
        sp = agents["size_agent"].prioritize(t)
        up = agents["urgency_agent"].prioritize(t)
        rp = agents["resource_demand_agent"].prioritize(t)
        final = 0.5 * sp + 0.3 * up + 0.2 * rp
        t.priority = final
        size_ps.append(sp); urg_ps.append(up); res_ps.append(rp); final_ps.append(final)
    return size_ps, urg_ps, res_ps, final_ps

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file_path", type=str, default="data/GoCJ_Dataset_1000.txt")
    parser.add_argument("--num_nodes", type=int, default=6)
    parser.add_argument("--num_vms", type=int, default=10)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epsilon_decay", type=float, default=0.995)
    args = parser.parse_args()

    dataset = load_dataset(args.file_path)
    tasks = [Task(id=i, size=s) for i, s in enumerate(dataset)]

    agents = build_multi_agent()
    size_ps, urg_ps, res_ps, final_ps = compute_priorities(tasks, agents)
    plot_priorities(tasks, size_ps, urg_ps, res_ps, final_ps)

    tasks.sort(key=lambda t: t.priority, reverse=True)

    state_size = args.num_nodes * args.num_vms * 3 + 2
    action_size = args.num_nodes * args.num_vms
    rl_agent = RainbowDQNAgent(state_size=state_size, action_size=action_size, epsilon_decay=args.epsilon_decay)

    env = FogEnvironment(num_nodes=args.num_nodes, num_vms_per_node=args.num_vms, rl_agent=rl_agent)

    rewards = []
    for ep in range(args.episodes):
        print(f"Episode {ep + 1}/{args.episodes}")
        ep_reward = 0.0
        for task in tasks:
            env.add_task(task)
            state = env.get_state(task)
            action = env.agent.act(state)
            next_state, reward, done = env.step(action, task)
            env.agent.remember(state, action, reward, next_state, done)
            env.agent.replay(batch_size=args.batch_size)
            ep_reward += reward
        rewards.append(ep_reward)
        env.evaluate_metrics()
        print(f"Metrics for Episode {ep + 1}:")
        print(f"  Makespan: {env.makespan_history[-1]:.2f}")
        print(f"  Energy Consumption: {env.energy_consumption_history[-1]:.2f}")
        print(f"  Reliability: {env.reliability_history[-1]:.2f}")
        print(f"  Scalability: {env.scalability_history[-1]:.2f}")
        print(f"  Fault Tolerance: {env.fault_tolerance_history[-1]:.2f}")

    plot_assignments(env.job_assignments, len(tasks), args.episodes)

if __name__ == "__main__":
    main()
