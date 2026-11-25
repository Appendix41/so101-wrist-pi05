# Publish demonstrations to Hugging Face · 数据发布

GitHub 放代码与汇总结果；Hugging Face 的 **dataset** 仓库存腕部视频、关节轨迹和元数据。只上传 MP4 无法还原训练样本。[LeRobotDataset v3](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3) 通过索引把 `meta/`、`data/` 和 `videos/` 关联起来，不要手删分片来截取样本。

## 当前公开数据集

完整的 51 条遥操数据已公开发布：[Appendix41/so101-wrist-teleop-full](https://huggingface.co/datasets/Appendix41/so101-wrist-teleop-full)。其中包含 26,261 帧、30 fps 腕部视频、六轴关节状态与动作，以及训练所需的 LeRobot v3.0 元数据。无需 Hugging Face 登录即可读取。实验划分为 `#0–44` 训练、`#45–50` 验证；Hub 上的 `train` 存储 split 包含全部 51 条，请按 episode ID 重现原划分。微调模型权重没有发布。

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset

repo = "Appendix41/so101-wrist-teleop-full"
options = {"revision": "v3.0", "video_backend": "pyav"}
train = LeRobotDataset(repo, episodes=list(range(45)), **options)
validation = LeRobotDataset(repo, episodes=list(range(45, 51)), **options)
```

## 1. 只导出需要的完整 episode

在[项目环境](TRAINING.md#environment)中，从已经结束录制的目录或训练快照读取：

```bash
export DATASET_ROOT=/absolute/path/to/finalized-dataset
python scripts/export_sample.py --source "$DATASET_ROOT" \
  --episodes 0 1 2 --out .local/hf-sample \
  --task-label 'Pick up the object and place it in the container.'
```

输出是一个**新的、独立可读的**数据集。`--task-label` 只改导出副本的任务文字；视频、状态和动作不做匿名化。保留原始任务指令请省略此参数。脚本逐条对比六轴轨迹、帧号、时间戳，并用 LeRobot 读回每条的首尾帧。新数据卡注明来源 episode；副本从 `#0` 重新编号。训练与报告的结果基于原始文字，不是用修改后的副本训练的。

要导出全量，用 `--all` 取代 `--episodes 0 1 2`，并使用新目录例如 `.local/hf-full` 和不同的 HF 仓库名。全量未改指令的副本才适合复现实验；公开前自己决定是否要披露这些文字。

## 2. 先在本地审阅

```bash
python scripts/publish_dataset.py --root .local/hf-sample
```

这一步**不登录、不联网、不上传**，只打印数量、体积和文件清单。逐段查看 `videos/`，确认没有不希望发布的人脸、屏幕、反射、住址或工位信息。核对 `README.md` 和任务文字；公开发布前再决定数据授权条款，项目不代为选择许可证。

## 3. 上传成新的私有 dataset

以下流程用于创建额外的数据集副本；完整版已经公开，不需要重复上传。

GitHub 和 Hugging Face 是两个独立的账号授权。只在自己的终端登录，使用能在目标命名空间创建、写入数据集的 HF 凭据，不要将令牌发送到聊天或写入脚本。

```bash
hf auth login
hf auth whoami
python scripts/publish_dataset.py --root .local/hf-sample \
  --repo-id YOUR_HF_USERNAME/so101-wrist-teleop-sample --upload-private
```

将 `YOUR_HF_USERNAME` 换成 `hf auth whoami` 显示的用户名。脚本只允许**新建私有**仓库：同名已存在则停止，不覆盖；确认仓库确实私有才传文件。一次提交中仅上传审阅过的数据文件和数据卡，最后为该提交打 `v3.0` 标签。上传中断后先到 Hub 检查已创建的仓库和提交，不要直接重复创建同名库。如要公开额外副本，先完成下面的读回，再自行修改该副本的仓库可见性。

## 4. 从 Hub 读回

完整版是公开的，在安装好 LeRobot 的环境中无需登录即可读回：

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ds = LeRobotDataset("Appendix41/so101-wrist-teleop-full",
                    revision="v3.0", video_backend="pyav")
print(ds.num_episodes, ds.num_frames)  # 51, 26261
print(ds[0]["observation.images.wrist"].shape, ds[0]["action"].shape)
```

图像张量为 `[3,480,640]`，**单帧**动作为 `[6]`。训练时数据加载器设置未来时间偏移后才组成 `[50,6]` 的动作段。

上游资料：[HF 认证与 CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli) · [仓库与标签](https://huggingface.co/docs/huggingface_hub/en/guides/repository) · [文件上传](https://huggingface.co/docs/huggingface_hub/en/guides/upload)。
