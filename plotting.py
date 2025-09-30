import matplotlib.pyplot as plt

def plot_priorities(tasks, size_p, urg_p, res_p, final_p):
    task_ids = [t.id for t in tasks]
    fig, ax = plt.subplots(figsize=(7,4))
    ax.set_xlabel("Task ID")
    ax.set_ylabel("Priority Score")
    ax.set_title("Agents Task Prioritization")
    max_priority = max(max(size_p), max(urg_p), max(res_p), max(final_p))
    ax.set_ylim(0, max_priority * 1.1)
    ax.scatter(task_ids, size_p, label="Size Agent", marker="o")
    ax.scatter(task_ids, urg_p, label="Urgency Agent", marker="^")
    ax.scatter(task_ids, res_p, label="Resource Agent", marker="s")
    ax.scatter(task_ids, final_p, label="Final Priority", marker="x")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.show()

def plot_assignments(job_assignments, tasks_per_episode, num_episodes):
    fog_nodes = sorted({node_id for _, node_id in job_assignments})
    job_counts = {node: [] for node in fog_nodes}
    for ep in range(num_episodes):
        start = ep * tasks_per_episode
        end = (ep + 1) * tasks_per_episode
        ep_jobs = job_assignments[start:end]
        counts = {node: 0 for node in fog_nodes}
        for _, node_id in ep_jobs:
            counts[node_id] += 1
        for node in fog_nodes:
            job_counts[node].append(counts[node])
    plt.figure(figsize=(7,4))
    for node in fog_nodes:
        plt.plot(job_counts[node], label=f"Fog Node {node}")
    plt.xlabel("Episode")
    plt.ylabel("Number of Tasks")
    plt.title("Tasks Assigned to Each Fog Node")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.show()
