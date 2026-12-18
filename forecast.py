from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

import config as c


def load_sales():
    book = Path("Online Retail.xlsx")
    if not book.exists():
        url = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
        with urlopen(url, timeout=180) as response:
            with ZipFile(BytesIO(response.read())) as archive:
                book = BytesIO(archive.read(book.name))

    df = pd.read_excel(book, usecols=["InvoiceNo", "StockCode", "InvoiceDate", "Quantity", "UnitPrice"],
                       dtype={"InvoiceNo": "string", "StockCode": "string"})
    invoice = df.InvoiceNo.str.strip()
    sku = df.StockCode.str.strip().str.upper()
    day = df.InvoiceDate.dt.normalize()
    keep = (invoice.str.fullmatch(r"[0-9]{6}") & sku.str.fullmatch(r"[0-9]{5}[A-Z]*")
            & (df.Quantity > 0) & (df.UnitPrice > 0) & (day < "2011-12-09"))
    sales = df.loc[keep, "Quantity"].groupby([sku[keep], day[keep]]).sum().unstack()
    dates = pd.date_range("2010-12-01", "2011-12-08")
    return sales.reindex(columns=dates).fillna(0).astype(int).sort_index()


def split(sales):
    v = sales.columns.get_loc(c.VAL_START)
    t = sales.columns.get_loc(c.TEST_START)
    train = sales.iloc[:, :v]
    days = (train > 0).sum(axis=1)
    keep = (days >= 14) & (train.iloc[:, -c.CONTEXT:] > 0).any(axis=1)
    groups = pd.cut(days[keep] / v, [0, .10, .35, 1.01], right=False,
                    labels=["Редкие", "Умеренные", "Частые"])
    train_starts = range(v - c.HORIZON, c.CONTEXT - 1, -c.HORIZON)[::-1]
    val_starts = range(v, t, c.HORIZON)
    test_starts = range(t, sales.shape[1], c.HORIZON)
    return sales.loc[keep], groups, train_starts, val_starts, test_starts


def weekly(history):
    return np.tile(history[:, -7:], (1, c.HORIZON // 7))


def features(history):
    weeks = history[:, -c.CONTEXT:].reshape(len(history), -1, 7)
    scale = 1 + weeks.mean(axis=(1, 2))
    x = np.column_stack([np.log1p(weeks.mean(axis=2) / scale[:, None]),
                         (weeks > 0).mean(axis=2), (weeks > 0).mean(axis=1),
                         np.log1p(scale) / 3])
    return x, scale


def windows(data, starts):
    x, scale = zip(*(features(data[:, :i]) for i in starts))
    y = np.vstack([data[:, i:i + c.HORIZON] for i in starts])
    return np.vstack(x), np.concatenate(scale), y


def parts(z):
    level = z[:, :1] + z[:, 1:2] * np.linspace(-1, 1, c.HORIZON)
    week = z[:, 2:] - z[:, 2:].mean(axis=1, keepdims=True)
    return level, np.tile(week, (1, c.HORIZON // 7))


def predict(z, scale):
    level, season = parts(z)
    total = level + season
    result = np.stack([level, season, np.maximum(-total, 0), np.maximum(total, 0)], axis=-1)
    return result * scale[:, None, None]


def gradient(z, target):
    level, season = parts(z)
    d = level + season - target
    grad = d / np.sqrt(d**2 + c.SMOOTH**2) / c.HORIZON
    slope = grad @ np.linspace(-1, 1, c.HORIZON)
    week = grad.reshape(len(z), -1, 7).sum(axis=1)
    return np.column_stack([grad.sum(axis=1), slope, week - week.mean(axis=1, keepdims=True)])


def forward(params, x):
    w, b, v, a = params
    hidden = np.tanh(x @ w + b)
    return hidden, hidden @ v + a


def fit(data, train_starts, val_starts):
    x, scale, y = windows(data, train_starts)
    target = y / scale[:, None]
    xv, sv, yv = windows(data, val_starts)
    seed = c.SEED

    def init(shape, bound):
        nonlocal seed
        values = []
        for _ in range(np.prod(shape)):
            seed = (1664525 * seed + 1013904223) % 2**32
            values.append(bound * (seed / 2**31 - 1))
        return np.array(values).reshape(shape)

    bias = np.zeros(9)
    params = [init((x.shape[1], c.HIDDEN), .32), np.zeros(c.HIDDEN),
              init((c.HIDDEN, len(bias)), .14), bias]
    m, v = [[np.zeros_like(p) for p in params] for _ in range(2)]
    best_score, scores, step = np.inf, [], 0
    for epoch in range(1, c.EPOCHS + 1):
        # Фиксированный обход всех окон без повторов внутри эпохи.
        order = (7919 * np.arange(len(x)) + 104729 * epoch) % len(x)
        for start in range(0, len(x), c.BATCH):
            idx = order[start:start + c.BATCH]
            hidden, z = forward(params, x[idx])
            dz = gradient(z, target[idx])
            dh = (dz @ params[2].T) * (1 - hidden**2)
            grads = [x[idx].T @ dh, dh.sum(axis=0), hidden.T @ dz, dz.sum(axis=0)]

            # Шаг Adam
            step += 1
            rate = c.LR * np.sqrt(1 - .999**step) / (1 - .9**step)
            for i, p in enumerate(params):
                g = np.round(grads[i] / len(idx), 10)
                m[i] = .9 * m[i] + .1 * g
                v[i] = .999 * v[i] + .001 * g**2
                p -= rate * m[i] / (np.sqrt(v[i]) + 1e-8)

        pred = predict(forward(params, xv)[1], sv)
        score = np.abs(yv - pred[:, :, -1]).mean()
        scores.append(score)
        if score < best_score:
            best_score = score
            best = [p.copy() for p in params]
    return best, scores


def forecast(panel, groups, starts, params):
    data = panel.to_numpy(dtype=float)
    frames = []
    for i in starts:
        history = data[:, :i]
        x, scale = features(history)
        pred = predict(forward(params, x)[1], scale)
        future = slice(i, i + c.HORIZON)
        frame = pd.DataFrame({
            "StockCode": np.repeat(panel.index, c.HORIZON),
            "group": np.repeat(groups.to_numpy(), c.HORIZON),
            "origin": panel.columns[i],
            "date": np.tile(panel.columns[future], len(panel)),
            "step": np.tile(np.arange(1, c.HORIZON + 1), len(panel)),
            "actual": data[:, future].ravel().astype(int),
        })
        frame["naive50"] = weekly(history).ravel()
        frame[["level", "season", "correction", "forecast"]] = pred.reshape(-1, 4)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)
