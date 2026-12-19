from lerobot.datasets.lerobot_dataset import LeRobotDataset

for name in ["train_1k", "eval", "train_10k"]:
    try:
        ds = LeRobotDataset(repo_id="local/practice3", root=f"dataset/{name}")
        print(f"📁 {name}: episodes = {ds.meta.total_episodes}, frames = {ds.meta.total_frames}")
    except Exception as e:
        print(f"❌ {name}: ошибка — {e}")
