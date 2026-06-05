import warnings

warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from IPython import display
from datetime import datetime, timedelta
import datetime as dt
import pickle

# 引入自定义模块
from meta import config
from meta.data_processor import DataProcessor
from main import check_and_make_directories
from meta.data_processors.binance import Binance
from talib.abstract import MACD, RSI, CCI, DX

from sklearn import metrics
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

# from imblearn.over_sampling import SMOTE

from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from IPython.display import display, HTML

import os
from typing import List
from argparse import ArgumentParser
from meta import config
from meta.config_tickers import DOW_30_TICKER
from meta.config import (
    DATA_SAVE_DIR,
    TRAINED_MODEL_DIR,
    TENSORBOARD_LOG_DIR,
    RESULTS_DIR,
    INDICATORS,
    TRAIN_START_DATE,
    TRAIN_END_DATE,
    TEST_START_DATE,
    TEST_END_DATE,
    TRADE_START_DATE,
    TRADE_END_DATE,
    ERL_PARAMS,
    RLlib_PARAMS,
    SAC_PARAMS,
    ALPACA_API_KEY,
    ALPACA_API_SECRET,
    ALPACA_API_BASE_URL,
)

pd.options.display.max_columns = None

print("ALL Modules have been imported!")

# %% md

### 创建必要的文件夹

# %%

import os

"""
使用 check_and_make_directories() 替代如下写法：
if not os.path.exists("./datasets"):
    os.makedirs("./datasets")
if not os.path.exists("./trained_models"):
    os.makedirs("./trained_models")
if not os.path.exists("./tensorboard_log"):
    os.makedirs("./tensorboard_log")
if not os.path.exists("./results"):
    os.makedirs("./results")
"""

# 检查并创建用于保存数据、模型、日志和结果的目录
check_and_make_directories(
    [DATA_SAVE_DIR, TRAINED_MODEL_DIR, TENSORBOARD_LOG_DIR, RESULTS_DIR]
)

# %% md

### 下载数据、清洗及特征工程

# %%

ticker_list = ["BTCUSDT"]
TIME_INTERVAL = "1h" # 时间间隔为1小时
# start_date = '2015-01-01 00:00:00'
# end_date = '2020-01-01 00:00:00'

# 定义训练和交易的时间范围
TRAIN_START_DATE = "2015-01-01"
TRAIN_END_DATE = "2019-08-01"
TRADE_START_DATE = "2019-08-01"
TRADE_END_DATE = "2020-01-03"

# 定义需要计算的技术指标列表
technical_indicator_list = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "macd",
    "macd_signal",
    "macd_hist",
    "rsi",
    "cci",
    "dx",
]

if_vix = False
# 下载并清洗数据

# 初始化数据处理器，指定数据源为币安 (binance)
p = DataProcessor(
    data_source="binance",
    start_date=TRAIN_START_DATE,
    end_date=TRADE_END_DATE,
    time_interval=TIME_INTERVAL,
)
# 下载数据
p.download_data(ticker_list=ticker_list)
# 清洗数据
p.clean_data()
df = p.dataframe
print(f"p.dataframe: {p.dataframe}")


def add_technical_indicator(df, tech_indicator_list):
    """
    添加技术指标到 DataFrame 中。
    计算 MACD, RSI, CCI, DX 等指标。
    """
    # 暂不支持添加自定义技术指标
    # 使用默认指标：MACD、RSI、CCI、DX

    final_df = pd.DataFrame()
    for i in df.tic.unique():
        tic_df = df[df.tic == i].copy()
        # 计算 RSI (相对强弱指数)
        tic_df["rsi"] = RSI(tic_df["close"], timeperiod=14)
        # 计算 MACD (异同移动平均线)
        tic_df["macd"], tic_df["macd_signal"], tic_df["macd_hist"] = MACD(
            tic_df["close"], fastperiod=12, slowperiod=26, signalperiod=9
        )
        # 计算 CCI (顺势指标)
        tic_df["cci"] = CCI(
            tic_df["high"], tic_df["low"], tic_df["close"], timeperiod=14
        )
        # 计算 DX (动向指标)
        tic_df["dx"] = DX(tic_df["high"], tic_df["low"], tic_df["close"], timeperiod=14)
        final_df = final_df.append(tic_df)
    return final_df


# 对数据添加技术指标
processed_df = add_technical_indicator(df, technical_indicator_list)
print(f"processed_df: {processed_df.head()}")

# 删除不必要的列并将时间设置为索引
processed_df.index = pd.to_datetime(processed_df.time)
processed_df.drop("time", inplace=True, axis=1)
print(processed_df.tail(20))


# 重要：请根据 time_interval 设置合适的 pd.Timedelta，以获取对应周期的波动率
# if TIME_INTERVAL == '5m':
#     Delta = pd.Timedelta(minutes=5)
# elif TIME_INTERVAL == '1h':
#     Delta = pd.Timedelta(hours=1)
# else:
#     raise ValueError('当前时间框架尚未支持，请手动添加!')


def get_vol(prices, span=100):
    """
    计算波动率 (Volatility)。
    使用指数加权移动平均 (EWM) 的标准差来估计波动率。
    这在 Triple-Barrier Method 中用于动态调整止盈止损的宽度。
    """
    # 1. compute returns of the form p[t]/p[t-1] - 1
    # 1.1 find the timestamps of p[t-1] values
    # price.index as datetime format
    df0 = prices.pct_change()
    # 2. estimate rolling standard deviation
    df0 = df0.ewm(span=span).std()
    return df0


# 计算波动率并添加到数据中，移除包含 NaN 的行
data_ohlcv = processed_df.assign(volatility=get_vol(processed_df.close)).dropna()
print("data_ohlcv: ", data_ohlcv.head())

## 添加路径依赖：三重障碍法（Triple-Barrier Method）
### 标签定义如下：
# y = 2：先触及上界（止盈）
# y = 1：先触及右界（超时）
# y = 0：先触及下界（止损）
t_final = 25


def get_barriers(
    daily_volatility=data_ohlcv["volatility"],
    t_final=25,
    upper_lower_multipliers=[2, 2],
    price=data_ohlcv["close"],
):
    """
    计算 Triple-Barrier (三重障碍) 的具体数值。
    
    参数:
    daily_volatility: 每日波动率
    t_final: 垂直障碍（时间限制）的窗口大小
    upper_lower_multipliers: 上下障碍的乘数因子，用于乘以波动率
    price: 收盘价序列
    """
    prices = price[daily_volatility.index]
    # 创建容器
    barriers = pd.DataFrame(
        columns=[
            "days_passed",
            "price",
            "vert_barrier",
            "top_barrier",
            "bottom_barrier",
        ],
        index=daily_volatility.index,
    )
    for day, vol in daily_volatility.iteritems():
        days_passed = len(daily_volatility.loc[daily_volatility.index[0] : day])
        # 设置垂直障碍（时间截止点）
        if days_passed + t_final < len(daily_volatility.index) and t_final != 0:
            vert_barrier = daily_volatility.index[days_passed + t_final]
        else:
            vert_barrier = np.nan
        # 设置上障碍（止盈线）
        if upper_lower_multipliers[0] > 0:
            top_barrier = (
                prices.loc[day] + prices.loc[day] * upper_lower_multipliers[0] * vol
            )
        else:
            # 设为 NaN
            top_barrier = pd.Series(index=prices.index)
        # 设置下障碍（止损线）
        if upper_lower_multipliers[1] > 0:
            bottom_barrier = (
                prices.loc[day] - prices.loc[day] * upper_lower_multipliers[1] * vol
            )
        else:
            # 设为 NaN
            bottom_barrier = pd.Series(index=prices.index)

        barriers.loc[
            day,
            [
                "days_passed",
                "price",
                "vert_barrier",
                "top_barrier",
                "bottom_barrier",
            ],
        ] = (
            days_passed,
            prices.loc[day],
            vert_barrier,
            top_barrier,
            bottom_barrier,
        )

    return barriers


barriers = get_barriers()
print("barriers: ", barriers.head())

#### 生成数据集标签的函数（0, 1, 2）
# 0：触及止损
# 1：超时
# 2：触及止盈
# 下述注释说明了如何将当前分类问题改为回归：若将标签改为 (-1, 0, 1)，
# 并按替代方式处理垂直障碍，则“触及止盈”为 1，“触及垂直障碍”为 (-1, 1) 区间，
# “触及止损”为 -1，从而形成连续空间。


def get_labels():
    """
    根据价格走势是否触及障碍来生成标签 (0, 1, 2)。
    
    start: 窗口第一天
    end: 窗口最后一天
    price_initial: 第一天价格
    price_final: 最后一天价格
    top_barrier: 止盈限额
    bottom_barrier: 止损限额
    condition_pt: 触及上界条件
    condition_sl: 触及下界条件
    """
    barriers["label_barrier"] = None
    for i in range(len(barriers.index)):
        start = barriers.index[i]
        end = barriers.vert_barrier[i]
        if pd.notna(end):
            # 分配初始与结束价格
            # price_initial = barriers.price[start]
            # price_final = barriers.price[end]
            # 提取上下障碍
            top_barrier = barriers.top_barrier[i]
            bottom_barrier = barriers.bottom_barrier[i]

            # 设置止盈和止损触发条件
            # 检查在时间窗口内是否有任何价格触及上界或下界
            condition_pt = (barriers.price[start:end] >= top_barrier).any()
            condition_sl = (barriers.price[start:end] <= bottom_barrier).any()

            # 分配标签
            if condition_pt:
                barriers["label_barrier"][i] = 2 # 触及止盈
            elif condition_sl:
                barriers["label_barrier"][i] = 0 # 触及止损
            else:
                # 如需改为回归，可将标签改为 (-1, 0, 1) 并替换垂直障碍处理函数
                barriers["label_barrier"][i] = 1 # 超时/无操作
                # barriers['label_barrier'][i] = max(
                #           [(price_final - price_initial)/
                #             (top_barrier - price_initial), \
                #             (price_final - price_initial)/ \
                #             (price_initial - bottom_barrier)],\
                #             key=abs)
    return


get_labels()
print("barriers after labeling: ", barriers.head())
# 将障碍数据合并回主数据集，并删除最后 t_final + 1 行（因为它们没有足够的时间生成标签）
data_ohlcv = data_ohlcv.merge(
    barriers[["vert_barrier", "top_barrier", "bottom_barrier", "label_barrier"]],
    left_on="time",
    right_on="time",
)
data_ohlcv.drop(data_ohlcv.tail(t_final + 1).index, inplace=True)
print("data_ohlcv after labeling: ", data_ohlcv.head())
# 统计各标签的数量（0=止损，1=超时，2=止盈）
print(pd.Series(data_ohlcv["label_barrier"]).value_counts())

### 复制 AI4Finance 的 ActorPPO 神经网络结构
# https://github.com/AI4Finance-Foundation/ElegantRL/blob/master/elegantrl/agents/net.py
data_ohlcv = data_ohlcv.drop(
    ["vert_barrier", "top_barrier", "bottom_barrier", "adjusted_close", "tic"],
    axis=1,
)


class Net(nn.Module):
    """
    定义神经网络模型。
    这是一个包含残差连接思想的全连接网络。
    """
    def __init__(self):
        super(Net, self).__init__()

        self.state_dim = 12  # 输入特征维度
        self.mid_dim = 2**10  # 中间层维度 1024
        self.action_dim = 3  # 输出维度 3（卖/观望/买）

        # 参考 ActorPPO 中的模型（激活函数在 forward 中）

        # 初始层
        self.fc1 = nn.Linear(self.state_dim, self.mid_dim)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(self.mid_dim, self.mid_dim)

        # 残差层部分
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(self.mid_dim, self.mid_dim)
        self.hw1 = nn.Hardswish() # 使用 Hardswish 激活函数
        self.fc_out = nn.Linear(self.mid_dim, self.action_dim)

    def forward(self, x):
        x = x.float()

        # 初始层
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)

        # 残差层
        x = self.relu2(x)
        x = self.fc3(x)
        x = self.hw1(x)
        x = self.fc_out(x)
        return x


model_NN1 = Net()
print(model_NN1)


class ClassifierDataset(Dataset):
    """
    自定义 PyTorch Dataset 用于加载分类数据。
    """
    def __init__(self, X_data, y_data):
        self.X_data = X_data
        self.y_data = y_data

    def __getitem__(self, index):
        return self.X_data[index], self.y_data[index]

    def __len__(self):
        return len(self.X_data)


# 设置常量
batch_size = 16
epochs = 300

# 重新初始化数据引用
data = data_ohlcv

# 准备特征 X 和 标签 y
X = data[
    [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "rsi",
        "macd",
        "macd_signal",
        "macd_hist",
        "cci",
        "dx",
        "volatility",
    ]
].values
y = np.squeeze(data[["label_barrier"]].values).astype(int)

# 划分训练集与测试集
# stratify=y 确保划分后的类别比例一致
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=69
)

# 归一化输入
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 转换为 numpy 数组
X_train, y_train = np.array(X_train), np.array(y_train)
X_test, y_test = np.array(X_test), np.array(y_test)

# 初始化 Dataset 并构建 DataLoader
train_dataset = ClassifierDataset(
    torch.from_numpy(X_train).float(),
    torch.from_numpy(y_train.astype(int)).long(),
)
test_dataset = ClassifierDataset(
    torch.from_numpy(X_test).float(),
    torch.from_numpy(y_test.astype(int)).long(),
)


train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size)

test_loader = DataLoader(dataset=test_dataset, batch_size=1)
# 检查 GPU
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)

# 设置优化器与损失函数
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model_NN1.parameters(), lr=0.0001)


# 训练函数
def train(fold, model, device, trainloader, optimizer, epoch):
    model.train()
    correct_train = 0
    correct_this_batch_train = 0
    total_train_loss = 0
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        train_loss = criterion(output, target.flatten())
        train_loss.backward()
        optimizer.step()

        if batch_idx % 100 == 0:
            print(
                "Train Fold/Epoch: {}/{} [{}/{} ({:.0f}%)]\ttrain_loss: {:.6f}".format(
                    fold,
                    epoch,
                    batch_idx * len(data),
                    len(train_loader.dataset),
                    100.0 * batch_idx / len(train_loader),
                    train_loss.item(),
                )
            )

        # 计算训练集准确率
        total_train_loss += train_loss.item()
        _, y_pred_tags_train = torch.max(output, dim=1)
        correct_this_batch_train = y_pred_tags_train.eq(
            target.flatten().view_as(y_pred_tags_train)
        )
        correct_train += correct_this_batch_train.sum().item()

    return correct_train, train_loss


# 测试函数
def test(fold, model, device, test_loader, correct_train, train_loss):
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += criterion(output, target.flatten()).item()  # 逐批累加损失

            # 计算测试集准确率
            _, y_pred_tags = torch.max(output, dim=1)
            correct_this_batch = y_pred_tags.eq(target.flatten().view_as(y_pred_tags))
            correct += correct_this_batch.sum().item()

    test_loss /= len(test_loader.dataset)
    train_loss /= len(train_loader.dataset)

    # 输出每轮训练集指标
    # TODO: 批量训练损失汇总仍存在误差
    print(
        "\nTrain set for fold {}: Average train_loss: {:.4f}, Accuracy: {}/{} ({:.5f}%)".format(
            fold,
            train_loss,
            correct_train,
            len(train_loader.dataset),
            100 * correct_train / len(train_loader.dataset),
        )
    )

    # 输出每轮测试集指标
    print(
        "Test set for fold {}:  Average test_loss:  {:.4f}, Accuracy: {}/{} ({:.5f}%)\n".format(
            fold,
            test_loss,
            correct,
            len(test_loader.dataset),
            100 * correct / len(test_loader.dataset),
        )
    )


model_NN1.to(device)

# 折数标识（尚未实现 PurgedKFold，可忽略）
# 当 epochs=300 时训练约需 1 小时
epochs = 100
fold = 0
for epoch in range(1, epochs + 1):
    correct_train, train_loss = train(
        fold, model_NN1, device, train_loader, optimizer, epoch
    )
    test(fold, model_NN1, device, test_loader, correct_train, train_loss)


# 保存模型到磁盘

# 可选：使用 google.colab 下载文件

filename = "model_NN1"
out = open(filename, "wb")

with open(filename + ".pkl", "wb") as fid:
    pickle.dump(model_NN1, fid)

# 从 pickle 文件加载模型
with open(filename + ".pkl", "rb") as fid:
    model_NN1 = pickle.load(fid)

with torch.no_grad():
    # 在测试集上计算指标
    model_NN1.eval()

    # 预测概率
    y_pred_nn1_proba = model_NN1(torch.from_numpy(X_test).float().to(device))
    y_pred_nn1 = torch.argmax(y_pred_nn1_proba, dim=1)
    y_pred_nn1 = y_pred_nn1.cpu().detach().numpy()

# 输出预测标签去重值
print("labels in prediction:", np.unique(y_pred_nn1), "\n")

# 输出分类报告
label_names = ["long", "no bet", "short"]
print(classification_report(y_test.astype(int), y_pred_nn1, target_names=label_names))


def perturbation_rank(model, x, y, names):
    """
    计算特征重要性排名 (Permutation Importance)。
    原理：通过随机打乱某个特征的顺序，观察模型误差增加的程度。
    误差增加越多，说明该特征越重要。
    """
    errors = []

    X_saved = x
    y = y.flatten()

    with torch.no_grad():
        model.eval()
        for i in range(x.shape[1]):
            # 转为 numpy，按列打乱，转回张量并预测
            x = x.detach().numpy()
            np.random.shuffle(x[:, i])
            x = torch.from_numpy(x).float().to(device)
            pred = model(x)

            # 注意：log_loss 的输入应为（分类目标，预测概率）
            pred = pred.cpu().detach().numpy()
            error = metrics.log_loss(y, pred)
            errors.append(error)

            # 重置 x
            x = X_saved

    max_error = np.max(errors)
    importance = [e / max_error for e in errors]

    data = {"name": names, "error": errors, "importance": importance}
    result = pd.DataFrame(data, columns=["name", "error", "importance"])
    result.sort_values(by=["importance"], ascending=[0], inplace=True)
    result.reset_index(inplace=True, drop=True)
    return result


names = list(data_ohlcv.columns)
names.remove("label_barrier")
rank = perturbation_rank(
    model_NN1,
    torch.from_numpy(X_test).float(),
    torch.from_numpy(y_test.astype(int)).long(),
    names,
)

print(display(rank))
