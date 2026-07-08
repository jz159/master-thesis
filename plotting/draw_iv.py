from types import SimpleNamespace
import matplotlib.pyplot as plt
from pricers.COS import price_dataframe_cos
import numpy as np
from load_data import load_option_data_csv
from analytics.calculate_iv import implied_vol_heston, implied_vol_market
from analytics.BS_benchmark import load_bs_sigma_from_heston_moments

path = r"C:\Users\urein\Desktop\master arbeit\Pycharmprojekt\data\cleaned_call_only_heston_data.csv"
df = load_option_data_csv(path)

# 1. define calibration parameter
params_best = SimpleNamespace(
    kappa_star=4.00627,
    theta_star=0.03782,
    sigma=0.55050,
    rho=-0.69224,
    v0=0.01722
)

# 2. copy raw data
df_iv = df.copy()

# 3. 统一 option type
df_iv["Type"] = df_iv["Type"].str.lower()

# 4. 用 Heston-COS 计算模型价格
df_iv["Heston_Price"] = price_dataframe_cos(df_iv, params_best, N=256)

# 5. For market IV, use the IV_Web value directly from the table.
df_iv["Market_IV"] = df_iv["IV_Web"]

# calculate market IV using Mid price
#df_iv["Market_IV"] = df_iv.apply(
    #lambda row: implied_vol_market(S=row["S0"],K=row["Strike"],T=row["T"],r=row["r"],q=row["q"],market_option_price=row["Mid"],option_type=row["Type"]),axis=1)


# 6. Heston price 转成 BS implied volatility
df_iv["Heston_IV"] = df_iv.apply(
    lambda row: implied_vol_heston(
        S=row["S0"],
        K=row["Strike"],
        T=row["T"],
        r=row["r"],
        q=row["q"],
        heston_option_price=row["Heston_Price"],
        option_type=row["Type"]
    ),
    axis=1
)


# draw
df_plot = df_iv.dropna(subset=["Market_IV", "Heston_IV"]).copy()
df_plot["Type"] = df_plot["Type"].str.lower()

#selected_T = [0.164383562, 0.249315068, 0.969863014, 1.545205479]
#for T in selected_T:
    #temp = df_plot[np.isclose(df_plot["T"], T, atol=1e-8)].sort_values("Strike").copy()


for T in sorted(df_plot["T"].unique()):
    temp = df_plot[df_plot["T"] == T].sort_values("Strike").copy()


    S0_value = temp["S0"].iloc[0]

    plt.figure(figsize=(12, 7))

    # 只画两条线
    plt.plot(temp["Strike"],temp["Market_IV"],"o-",label="Market IV",linewidth=1.5,markersize=4)

    plt.plot(temp["Strike"],temp["Heston_IV"],"s--",label="Heston IV",linewidth=1.5,markersize=4)

    # ATM / S0 竖线
    plt.axvline(S0_value,linestyle=":",linewidth=2,label="ATM / S0")

    # 在图上标注左右区域
    ymin, ymax = plt.ylim()
    xmin, xmax = plt.xlim()

    plt.text(xmin + 0.08 * (xmax - xmin),ymax - 0.08 * (ymax - ymin),"ITM Call region",ha="left")

    plt.text(S0_value + 0.05 * (xmax - xmin),ymax - 0.08 * (ymax - ymin),"OTM Call region",ha="left")

    plt.xlabel("Strike")
    plt.ylabel("Implied Volatility")
    plt.title(f"Market IV vs Heston IV, T={T:.4f}")
    plt.legend()
    plt.grid(True)
    plt.show()

# plot_dir = r"C:\Users\urein\Desktop\master arbeit\Pycharmprojekt\figures\heston_iv"
