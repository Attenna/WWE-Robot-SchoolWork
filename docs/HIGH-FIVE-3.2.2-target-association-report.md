# HIGH FIVE 3.2.2：绿牌持有者目标关联修复

## 修复内容

- 新增 `perception/targeting.py`：把 RGB 检测器输出的绿牌 bbox 与相机标定投影的举牌位置做一对一关联，不读取 `green` 颜色真值。
- `VisionPerception.select_green_target()`：启动入场前，从当前 RGB 帧检测绿牌，并要求同一观众具有视觉检测到的举手，选择沿 +X 路线最先遇到的合格目标。
- 颜色视觉模式按目标观众掌心动态设置路线停靠点；没有合格目标时不创建 HIGH FIVE gate，不抢占上肢。
- `HighFiveGate` 使用选定观众的手部几何和动态停靠点执行可达性检查。
- 事件增加 `target_fan_id`、`target_sign_bbox`、`target_sign_owner`、`perception_source`。
- 实时绿牌调试窗口增加牌框到观众锚点的关联线，并突出选定目标。
- 新增随机布局目标关联测试。

## 本地可执行验证

- `python -m compileall -q perception run_demo.py g1_arena scripts tests`：通过。
- 使用 14 个随机种子（1、3、5、6、7、8、12、15、19、42、201、204、207、210）生成场景清单，以投影牌框模拟检测器输出，验证牌框与观众身份一对一关联及举手目标选择：14/14 通过。
- 其中 seed 1、12、19 没有同时满足绿牌和举手的观众，选择器正确返回无目标；其余种子均选择沿路线最先遇到的绿牌举手观众。

## 验证限制

当前执行环境没有安装 MuJoCo，且无法联网安装，因此未能在此环境运行真实 MuJoCo 摄像机渲染、接触仿真或完整 pytest。上面的随机种子测试验证的是相机投影和关联逻辑，不是 RGB 图像检测召回率，也不冒充真实仿真验收。请在原 Windows 项目的 `.venv` 中运行完整回归。

## Windows 验收命令

```powershell
$env:PYTHONPATH="$PWD\output\hf3-cv"
.\.venv\Scripts\python.exe -m pytest tests/test_green_targeting.py tests/test_green_signs.py tests/test_high_five_32.py -q
```

```powershell
$env:PYTHONPATH="$PWD\output\hf3-cv"
.\.venv\Scripts\python.exe run_demo.py --seed 7 --perception color --camera interaction_neg --green-debug
```

启动日志应出现 `[绿牌目标] 绿牌 bbox -> fan_id`。调试窗口中应显示牌框到观众锚点的关联线，选中观众标记为 `TARGET`。如果没有检测到合格目标，应看到“放弃击掌”，不得回退到固定 `fan_int_neg_3`。
