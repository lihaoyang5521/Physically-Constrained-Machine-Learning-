import matplotlib.pyplot as plt
import contextlib 
import seaborn as sns
import pandas as pd
import numpy as np
import joblib
import traceback
import random
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import PowerTransformer, RobustScaler
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import lightgbm as lgb
from lightgbm.callback import early_stopping
from category_encoders import LeaveOneOutEncoder
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
import optuna
from optuna.samplers import TPESampler
from tqdm import tqdm
from common_classes import SerializableColumnTransformer, MonitoredKNNImputer
import scienceplots
plt.ion()  
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import scienceplots 
import shap

def plot_simplified_stacked_emission_breakdown(
    test_df,                    
    emission_models,            
    preprocessor,              
    feature_names_processed,    
    emission_cols,             
    feature_categories,         
    selected_scenarios=None     
):
    
    try:
        print("\n--- 开始生成简化的堆叠排放分解图 ---")
        # --- 1. 准备预测数据 ---
        print("  1. 预处理测试数据并进行细分项预测...")
        test_df_copy = test_df.copy() # 使用副本

        try:
            expected_cols = preprocessor.feature_names_
            missing_cols = [col for col in expected_cols if col not in test_df_copy.columns]
            if missing_cols:
                warnings.warn(f"    测试数据缺少预处理器期望的列: {missing_cols}。将尝试填充NaN。")
                for col in missing_cols:
                    test_df_copy[col] = np.nan
                X_test_processed = preprocessor.transform(test_df_copy[expected_cols])
            else:
                X_test_processed = preprocessor.transform(test_df_copy[expected_cols])

        except Exception as e:
             print(f"    错误：预处理测试数据时发生错误: {e}")
             return {'status': 'error', 'error': f'Preprocessing error: {e}'}

        X_to_predict = X_test_processed

        id_cols = ['Battery_Type', 'Component_Country', 'Assembly_Country']
        id_cols = [col for col in id_cols if col in test_df_copy.columns]
        if not id_cols:
             warnings.warn("Cannot find ID columns (Battery_Type, etc.) in test_df for plotting breakdown.")
             predictions_df = pd.DataFrame(index=test_df_copy.index)
        else:
             predictions_df = test_df_copy[id_cols].copy()

        pred_col_names_map = {}
        all_preds_ok = True
        for col in emission_cols:
            pred_col_name = f"pred_{col}"
            pred_col_names_map[col] = pred_col_name
            if col in emission_models:
                model = emission_models[col]
                try:
                    pred = model.predict(X_to_predict)
                    if getattr(model, 'material_zero_check', False) and getattr(model, 'feature_idx', -1) != -1:
                        f_idx = model.feature_idx
                        if 0 <= f_idx < X_to_predict.shape[1]:
                            zero_mask = np.abs(X_to_predict[:, f_idx]) < 1e-6
                            pred[zero_mask] = 0.0
                        else:
                            warnings.warn(f"Plotting {col}: Invalid feature_idx {f_idx} for processed data shape {X_to_predict.shape}. Skipping zero check.")
                    predictions_df[pred_col_name] = np.maximum(pred, 0)
                except Exception as e:
                    print(f"    错误：预测分项排放 '{col}' 失败: {e}")
                    predictions_df[pred_col_name] = 0
                    all_preds_ok = False
            else:
                warnings.warn(f"    警告：找不到分项模型 '{col}'，其预测值将为0。")
                predictions_df[pred_col_name] = 0

        print("  细分项预测完成。")


        print("  2. 定义排放大类并聚合...")
        category_mapping = {}
        

        actual_energy_emission_cols = feature_categories.get('electricity_emission_cols', []) + \
                                      feature_categories.get('heat_emission_cols', [])
        print(f"    DEBUG: 识别出的实际能源排放列: {actual_energy_emission_cols}") # 再次确认



        for col in emission_cols: # 遍历所有传递进来的排放列名
            col_lower = col.lower()
            mapped = False 


            if col in actual_energy_emission_cols:
                category_mapping[col] = 'Energy (Electricity & Heat)'
                mapped = True

            # --- 步骤 2: 如果不是能源列，再判断其他明确类别 ---
            if not mapped and 'cathode' in col_lower and 'carbon_emissions' in col_lower:
                if 'carbon_black' not in col_lower and 'binder' not in col_lower:
                     category_mapping[col] = 'Cathode Materials'
                     mapped = True
                elif 'carbon_black' in col_lower:
                     category_mapping[col] = 'Other Materials' # 或 'Additives'
                     mapped = True
                elif 'binder' in col_lower and 'cathode' in col_lower :
                     category_mapping[col] = 'Other Materials' # 或 'Binders'
                     mapped = True
            elif not mapped and 'anode' in col_lower and 'carbon_emissions' in col_lower:
                if 'binder' not in col_lower and 'graphite' in col_lower:
                     category_mapping[col] = 'Anode Materials (Graphite)'
                     mapped = True
                elif 'binder' in col_lower and 'anode' in col_lower:
                     category_mapping[col] = 'Other Materials' # 或 'Binders'
                     mapped = True
            elif not mapped and 'electrolyte' in col_lower and 'carbon_emissions' in col_lower:
                category_mapping[col] = 'Electrolyte'
                mapped = True
            elif not mapped and ('foil' in col_lower or 'tab' in col_lower or 'container' in col_lower or 'separator' in col_lower or 'cpp' in col_lower or 'pet' in col_lower or 'nylon' in col_lower) and 'carbon_emissions' in col_lower:
                category_mapping[col] = 'Packaging & Components'
                mapped = True
            elif not mapped and 'miscellaneous' in col_lower and 'carbon_emissions' in col_lower: # 更明确地判断杂项
                 category_mapping[col] = 'Other'
                 mapped = True

            # --- 步骤 3: 如果以上所有明确类别都未匹配，则归入 'Other' ---
            if not mapped:
                # 可以在这里加一个警告，看看哪些列最终落入了 Other
                warnings.warn(f"排放列 '{col}' 未能匹配明确类别，归入 'Other'。请检查映射规则。")
                category_mapping[col] = 'Other'

        print(f"    DEBUG: 最终类别映射结果: {category_mapping}")

        for energy_col in actual_energy_emission_cols:
            if category_mapping.get(energy_col) != 'Energy (Electricity & Heat)':
                print(f"    ERROR: 能源列 '{energy_col}' 被错误映射到: {category_mapping.get(energy_col)}")

        aggregated_preds = pd.DataFrame(index=predictions_df.index)
        defined_categories = ['Cathode Materials', 'Anode Materials (Graphite)', 'Energy (Electricity & Heat)', 'Electrolyte', 'Packaging & Components', 'Other Materials','Other']
        for category_name in defined_categories:
            cols_in_category = [orig_col for orig_col, cat in category_mapping.items() if cat == category_name]
            pred_cols_to_sum = [pred_col_names_map[orig_col] for orig_col in cols_in_category if orig_col in pred_col_names_map]
            if pred_cols_to_sum: aggregated_preds[category_name] = predictions_df[pred_cols_to_sum].sum(axis=1)
            else: aggregated_preds[category_name] = 0


        if not id_cols:
             plot_df = aggregated_preds.copy() 
        else:
             plot_df = pd.concat([predictions_df[id_cols], aggregated_preds], axis=1)
        print("  聚合到大类完成。")


        print("  4. 按场景分组聚合后的排放...")

        if not id_cols:
             print("    错误：缺少 Battery_Type, Component_Country, 或 Assembly_Country 列，无法按场景分组。")

             grouped_means_agg = plot_df.mean().to_frame().T 
             warnings.warn("缺少场景分组列，将计算并绘制全局平均排放构成。")
             if grouped_means_agg.empty:
                  return {'status': 'error', 'error': 'Cannot group by scenario due to missing ID columns and no data to aggregate.'}
        else:
             grouping_cols = id_cols # 使用实际存在的 ID 列进行分组
             aggregated_emission_cols = list(defined_categories)

             try:
                 grouped_means_agg_all = plot_df.groupby(grouping_cols)[aggregated_emission_cols].mean()
             except KeyError as e:
                  print(f"    错误：聚合后分组时列名错误: {e}。可用列: {plot_df.columns.tolist()}")
                  return {'status': 'error', 'error': f'Aggregated Grouping KeyError: {e}'}

             # --- 筛选场景 ---
             if selected_scenarios:
                 print(f"  筛选指定的 {len(selected_scenarios)} 个代表性场景进行绘图...")
                 try:
                     # 确保 selected_scenarios 中的元组顺序与 grouping_cols 一致
                     scenario_tuples = [tuple(s) for s in selected_scenarios]
                     grouped_means_agg = grouped_means_agg_all.loc[scenario_tuples]
                 except KeyError:
                     warnings.warn("部分指定的 selected_scenarios 在聚合结果中未找到，将只绘制找到的场景。")
                     existing_indices = [idx for idx in scenario_tuples if idx in grouped_means_agg_all.index]
                     if not existing_indices:
                          print("    错误：所有指定的场景都未在聚合结果中找到！")
                          return {'status': 'error', 'error': 'None of the selected scenarios were found in the aggregated data.'}
                     grouped_means_agg = grouped_means_agg_all.loc[existing_indices]
                 except Exception as e_filter:
                     print(f"    错误：筛选指定场景时出错: {e_filter}")
                     return {'status': 'error', 'error': f'Error filtering scenarios: {e_filter}'}
             else:
                 print("  未指定 selected_scenarios，将绘制所有找到的场景。")
                 grouped_means_agg = grouped_means_agg_all

        # --- 检查筛选后是否为空 ---
        if grouped_means_agg.empty:
             print("    错误：筛选后没有聚合数据可供绘图。")
             return {'status': 'error', 'error': 'No aggregated data left after filtering for selected scenarios'}

        # --- 打印筛选后的数值 ---
        print("\n--- 用于堆叠图的数据 (选定场景的平均排放构成 kgCO₂e) ---")
        with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.width', 1000):
             print(grouped_means_agg.round(2))
        print("--- 数据打印结束 ---\n")


        csv_save_path = 'stacked_emission_breakdown_selected_data.csv'
        try:
            
            if isinstance(grouped_means_agg.index, pd.MultiIndex):
                 data_to_save = grouped_means_agg.reset_index()
            else: 
                 data_to_save = grouped_means_agg.copy()
               
                 data_to_save.insert(0, 'Scenario', 'Global Average')

            data_to_save.to_csv(csv_save_path, index=False, encoding='utf-8-sig')
            print(f"  已将堆叠图数据保存至: {csv_save_path}")
        except Exception as e_csv:
            print(f"    错误：保存堆叠图数据到 CSV 时出错: {e_csv}")
            csv_save_path = None # 标记保存失败


        n_scenarios = len(grouped_means_agg)
        print(f"  5. 绘制 {n_scenarios} 个选定场景/全局平均的堆叠条形图...")
        fig_width = max(8, n_scenarios * 1.0)
        fig_height = 6
        colors = plt.cm.get_cmap('viridis', len(defined_categories)).colors # 使用 defined_categories 的长度

        try:
            with plt.style.context(['science', 'notebook', 'no-latex']):
                fig, ax = plt.subplots(figsize=(fig_width, fig_height))

                def format_index_simple(idx_tuple):
                  
                    if isinstance(idx_tuple, tuple) and len(id_cols) > 0: # 检查是否是元组且有分组列
                         
                         return f"{idx_tuple[grouping_cols.index('Battery_Type')]}\n({idx_tuple[grouping_cols.index('Component_Country')]}/{idx_tuple[grouping_cols.index('Assembly_Country')]})"
                    else:
                         return str(idx_tuple) # 直接返回索引值

                plot_data_agg = grouped_means_agg.copy()
              
                if id_cols and isinstance(plot_data_agg.index, pd.MultiIndex):
                    plot_data_agg.index = plot_data_agg.index.map(format_index_simple)

                plot_data_agg.plot(kind='bar', stacked=True, ax=ax,
                                   color=colors,
                                   width=0.7)

               
                if id_cols and n_scenarios > 1:
                     title = f'Emission Breakdown for Selected Scenarios ({n_scenarios} Scenarios)'
                     xlabel = 'Scenario (Batt_Type / Comp_Country / Assem_Country)'
                else:
                     title = 'Global Average Emission Breakdown'
                     xlabel = 'Overall Average'

                ax.set_title(title, fontsize=12, pad=15)
                ax.set_xlabel(xlabel, fontsize=10, labelpad=10)
                ax.set_ylabel('Average Predicted Carbon Emissions (kgCO₂e)', fontsize=10, labelpad=8)
                ax.tick_params(axis='x', rotation=45, ha='right', fontsize=9)
                ax.tick_params(axis='y', labelsize=9)
                ax.grid(axis='y', linestyle='--', alpha=0.6)

                ax.legend(title='Emission Category',
                          loc='center left', bbox_to_anchor=(1, 0.5),
                          fontsize=8, title_fontsize=9)

                plt.tight_layout(rect=[0, 0, 0.82, 0.95])
                save_path = 'stacked_emission_breakdown_selected_scenarios.png'
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"  选定场景/全局平均的堆叠图已保存至: {save_path}")
                plt.show()
                plt.close(fig)

        except ImportError:
             print("警告：未找到 'scienceplots' 库，将使用默认样式。")
             # ... (备用绘图逻辑，同样需要根据 id_cols 判断标题和标签) ...
             fig, ax = plt.subplots(figsize=(fig_width, fig_height))
             plot_data_agg = grouped_means_agg.copy()
             if id_cols and isinstance(plot_data_agg.index, pd.MultiIndex):
                  plot_data_agg.index = plot_data_agg.index.map(format_index_simple)

             plot_data_agg.plot(kind='bar', stacked=True, ax=ax, color=colors, width=0.7)

             if id_cols and n_scenarios > 1:
                  title = f'Emission Breakdown for Selected Scenarios ({n_scenarios} Scenarios)'
                  xlabel = 'Scenario (Batt_Type / Comp_Country / Assem_Country)'
             else:
                  title = 'Global Average Emission Breakdown'
                  xlabel = 'Overall Average'

             ax.set_title(title, fontsize=12, pad=15)
             ax.set_xlabel(xlabel, fontsize=10, labelpad=10)
             ax.set_ylabel('Average Predicted Carbon Emissions (kgCO₂e)', fontsize=10, labelpad=8)
             ax.tick_params(axis='x', rotation=45, ha='right', fontsize=9)
             ax.tick_params(axis='y', labelsize=9)
             ax.grid(axis='y', linestyle='--', alpha=0.6)
             ax.legend(title='Emission Category', loc='center left', bbox_to_anchor=(1, 0.5), fontsize=8, title_fontsize=9)
             plt.tight_layout(rect=[0, 0, 0.82, 0.95])
             save_path = 'stacked_emission_breakdown_selected_scenarios.png'
             plt.savefig(save_path, dpi=300, bbox_inches='tight')
             plt.show()
             plt.close(fig)

        # --- 更新返回值 ---
        return {'status': 'success',
                'plot_path': save_path,
                'data': grouped_means_agg.round(2),
                'csv_path': csv_save_path if 'csv_save_path' in locals() else None} # 返回 CSV 路径

    except Exception as e:
        print(f"绘制简化的堆叠排放分解图时发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return {'status': 'error', 'error': str(e)}
# ----------------------
# 可重复性设置

# ----------------------
def optimize_hyperparameters(X_train, y_train, X_val, y_val, sample_weights,  feature_mapping,
                            feature_idx=None, emission_type=None, n_trials=50):
    """
    使用Optuna进行超参数优化，考虑物理约束惩罚
    【修改】移除了基于 Raw_Total_Electricity 的惩罚
    """
    def objective(trial):
        params = {
           
             'n_estimators': trial.suggest_int('n_estimators', 200, 1000),
             'max_depth': trial.suggest_int('max_depth', 3, 8),
             'num_leaves': trial.suggest_int('num_leaves', 15, 63),
             'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
             'subsample': trial.suggest_float('subsample', 0.6, 1.0),
             'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
             'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10.0, log=True),
             'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True),
             'min_child_samples': trial.suggest_int('min_child_samples', 5, 50),
             'verbosity': -1,
             'n_jobs': -1
        }

        model = lgb.LGBMRegressor(**params, random_state=trial.number) # Add random state based on trial
        model.fit(
            X_train, y_train,
            sample_weight=sample_weights,
            eval_set=[(X_val, y_val)],
            eval_metric='rmse',
            callbacks=[
                lgb.early_stopping(stopping_rounds=50, verbose=False),
                lgb.log_evaluation(period=0)
            ]
        )

        # 早停
        if not hasattr(model, 'best_iteration_') or model.best_iteration_ is None or model.best_iteration_ <= 0:
             # Handle cases where early stopping might not set best_iteration_ properly
             # Or if training stops immediately
             # Check if model has 'best_score_' attribute from fitting with eval_set
             if hasattr(model, 'best_score_') and 'valid_0' in model.best_score_:
                 # Use last iteration if best_iteration_ is not valid but fitting completed
                 best_iter = model.booster_.current_iteration()
                 if best_iter <= 0: return float('inf') # Still problematic
             else:
                 return float('inf') # Cannot determine performance
        else:
             best_iter = model.best_iteration_


        
        y_pred = model.predict(X_val, num_iteration=best_iter)
        rmse = np.sqrt(mean_squared_error(y_val, y_pred))

        
        penalty = 0.0
        if emission_type == 'material' and feature_idx is not None:
            if 0 <= feature_idx < X_val.shape[1]: # Check index validity
                 zero_mask = X_val[:, feature_idx] < 1e-6
                 violations = np.sum(y_pred[zero_mask] > 1e-3) # Check for positive predictions on zero input
                 penalty = violations * 10.0 # Adjust penalty multiplier as needed
            else:
                 warnings.warn(f"Invalid feature_idx ({feature_idx}) for material penalty check. Max index: {X_val.shape[1]-1}")


        return rmse + penalty

    # Optuna study 
    study = optuna.create_study(
        direction='minimize',
        sampler=TPESampler(seed=42)
    )
    # Use progress_bar=True for visual feedback during optimization
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True) # Show progress

    print(f"\n=== Best parameters for {emission_type} model ===")
    # Handle case where no trials completed successfully
    try:
         print(f"Best RMSE (including penalty): {study.best_value:.4f}")
         print("Params:", study.best_params)
         return study.best_params
    except ValueError:
         print("Optuna study did not complete any successful trials.")
         # Return default parameters or raise an error
         return {} # Or return some default reasonable parameters
# ----------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    from sklearn import config_context
    with config_context(assume_finite=True, working_memory=128):
        np.random.seed(seed)

set_seed(42)

# ======================
# 自定义KNN填补器
# ======================


def categorize_features(df):
   
    material_cols = [
        'Cathode_active_material_1', 'graphite', 'Carbon_black_Cathode',
        'Binder_SBR_CMC_Anode', 'Binder_SBR_CMC_Cathode', 'Binder_PVDF_Anode',
        'Binder_PVDF_Cathode', 'Copper_Foil', 'Copper_Tab', 'Aluminum_Foil',
        'Aluminum_Tab', 'Aluminum_Container', 'Electrolyte_LiPF6',
        'Electrolyte_EC', 'Electrolyte_DMC', 'Plastic_PE_Separator',
        'Plastic_CPP_Container', 'Plastic_PET_Container', 'Nylon_Carbon_Fiber_Container'
    ]
    
    # 定义电力列
    electricity_cols = [
        'Mixing_anode', 'Mixing_cathode', 'Coating_anode', 'Coating_cathode',
        'Drying_anode', 'Drying_cathode', 'Calendering_anode', 'Calendering_cathode',
        'Slitting_anode', 'Slitting_cathode', 'Stacking', 'Filling',
        'Formation', 'Floor_heating', 'Dry_room'
    ]
    
    # 定义热力列
    heat_cols = [
        'Drying_anode_heat', 'Drying_cathode_heat', 'Dry_room_heat'
    ]
    
    # 定义杂项列
    misc_cols = ['Miscellaneous']
    
    # 过滤实际存在于数据中的列
    material_cols = [col for col in material_cols if col in df.columns]
    electricity_cols = [col for col in electricity_cols if col in df.columns]
    heat_cols = [col for col in heat_cols if col in df.columns]
    misc_cols = [col for col in misc_cols if col in df.columns]
    
    # 定义物料排放列
    material_emission_cols = []
    for col in material_cols:
        emission_col = f"{col}_Carbon_Emissions"
        if emission_col in df.columns:
            material_emission_cols.append(emission_col)
    
    # 定义能源排放列
    electricity_emission_col = 'Energy_Carbon_Emissions'
    if electricity_emission_col in df.columns:
        electricity_emission_cols = [electricity_emission_col]
    else:
        # 尝试找到电力过程排放列
        electricity_emission_cols = []
        for proc in electricity_cols:
            proc_emission = f"{proc}_Carbon_Emissions"
            if proc_emission in df.columns:
                electricity_emission_cols.append(proc_emission)
    
    # 定义热力排放列
    heat_emission_col = 'Heat_Carbon_Emissions'
    if heat_emission_col in df.columns:
        heat_emission_cols = [heat_emission_col]
    else:
        # 尝试找到热力过程排放列
        heat_emission_cols = []
        for proc in heat_cols:
            proc_emission = f"{proc}_Carbon_Emissions"
            if proc_emission in df.columns:
                heat_emission_cols.append(proc_emission)
    
    # 定义杂项排放列
    misc_emission_col = 'Miscellaneous_Carbon_Emissions'
    if misc_emission_col in df.columns:
        misc_emission_cols = [misc_emission_col]
    else:
        misc_emission_cols = []
    
    # 创建物料与排放的映射
    material_emission_mapping = {}
    for mat_col in material_cols:
        emission_col = f"{mat_col}_Carbon_Emissions"
        if emission_col in df.columns:
            # 添加预处理后的特征名称（num__前缀）
            material_emission_mapping[mat_col] = emission_col
    
    # 返回所有分类结果
    return {
        'material_cols': material_cols,
        'electricity_cols': electricity_cols,
        'heat_cols': heat_cols,
        'misc_cols': misc_cols,
        'material_emission_cols': material_emission_cols,
        'electricity_emission_cols': electricity_emission_cols,
        'heat_emission_cols': heat_emission_cols,
        'misc_emission_cols': misc_emission_cols,
        'total_emission_col': 'Total_Carbon_Emissions',
        'material_emission_mapping': material_emission_mapping
    }

# ======================
# 自定义预处理器类 
# ======================


def add_raw_energy_totals(df, feature_categories):
  
    electricity_cols = feature_categories['electricity_cols']
    heat_cols = feature_categories['heat_cols']
    
    # 创建副本以避免修改原始数据
    df_with_totals = df.copy()
    
    # 填充缺失值为0以避免计算错误
    for col in electricity_cols:
        if col in df_with_totals.columns:
            df_with_totals[col] = df_with_totals[col].fillna(0)
    
    for col in heat_cols:
        if col in df_with_totals.columns:
            df_with_totals[col] = df_with_totals[col].fillna(0)
    
    # 计算总量
    df_with_totals['Raw_Total_Electricity'] = df_with_totals[electricity_cols].sum(axis=1)
    df_with_totals['Raw_Total_Heat'] = df_with_totals[heat_cols].sum(axis=1)

    
    return df_with_totals

# ======================

# ======================

# 数据预处理函数，【修改】不再添加原始能源总量特征
# ======================
def preprocess_data(df, target_col, emission_cols, cat_cols, num_cols, feature_categories):
    """
    预处理数据，包括特征工程、填补缺失值和编码分类特征。

    """
   
    X = df.drop(columns=emission_cols + [target_col], errors='ignore') # Use errors='ignore' for safety
    y_emissions = df[emission_cols]
    y_total = df[target_col]

    # 保存原始特征顺序 (X 中包含的列)
    original_feature_order = X.columns.tolist()

    # 分类特征处理 Pipeline (不变)
    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('encoder', LeaveOneOutEncoder(sigma=0.05))
    ])

   
    num_pipeline = Pipeline([
        ('imputer', MonitoredKNNImputer(n_neighbors=3)),
        ('power_transform', PowerTransformer()),
        ('scaler', RobustScaler())
    ])

   
    preprocessor = SerializableColumnTransformer([
        ('cat', cat_pipeline, cat_cols),
        ('num', num_pipeline, num_cols)
    ], remainder='passthrough') # Use remainder='passthrough' initially to catch unexpected columns

   
    if hasattr(X[num_cols], 'columns'):
        num_pipeline.named_steps['imputer'].set_feature_names(X[num_cols].columns)

    # 拟合和转换数据
    print(f"  拟合预处理器，输入 X shape: {X.shape}")
    try:
        preprocessor.fit(X, y_total)
        X_processed = preprocessor.transform(X)
        # 【修改】获取处理后的特征名
        feature_names_processed = preprocessor.get_feature_names_out()
        print(f"  处理后特征数量: {len(feature_names_processed)}")
        print(f"  处理后特征形状: {X_processed.shape}")

        # 验证特征名数量是否匹配
        if X_processed.shape[1] != len(feature_names_processed):
             warnings.warn(f"预处理后特征矩阵列数 ({X_processed.shape[1]}) 与获取的特征名数量 ({len(feature_names_processed)}) 不匹配！检查 ColumnTransformer 配置。")
             # 尝试从 transformer 内部获取名称，作为备用方案
             try:
                  feature_names_processed = preprocessor.get_feature_names_out() # Try again or inspect transformers_
                  if X_processed.shape[1] != len(feature_names_processed):
                       raise ValueError("无法解析正确的特征名称数量。")
             except Exception as e_fn:
                  raise ValueError(f"特征名数量不匹配，且无法自动修正: {e_fn}")


    except Exception as e_preprocess:
         print(f"预处理过程中出错: {e_preprocess}")
         import traceback
         traceback.print_exc()
         raise # 重新抛出异常，让调用者知道失败了

    
    preprocessor.feature_names_ = original_feature_order # 原始输入 X 的列名
    preprocessor.feature_names_processed_ = feature_names_processed # 处理后的特征名
    preprocessor.feature_mapping_ = {name: i for i, name in enumerate(feature_names_processed)} # 处理后特征的映射

   
    return X_processed, y_emissions, y_total, preprocessor, feature_names_processed# ======================
# 生成约束样本函数
# ======================
def generate_constraint_samples(df, feature_categories):
    """
    生成满足物理约束的样本数据，考虑分类特征与连续特征之间的关系

    """
    synthetic_samples = []
    
    # 提取各类特征和排放列
    material_cols = feature_categories['material_cols']
    electricity_cols = feature_categories['electricity_cols']
    heat_cols = feature_categories['heat_cols']
    misc_cols = feature_categories['misc_cols']
    
    material_emission_cols = feature_categories['material_emission_cols']
    electricity_emission_cols = feature_categories['electricity_emission_cols']
    heat_emission_cols = feature_categories['heat_emission_cols']
    misc_emission_cols = feature_categories['misc_emission_cols']
    total_emission_col = feature_categories['total_emission_col']
    
    # ========= 1. 分层抽样模板 =========
    # 识别数据集中的分类特征
    cat_cols = []
    if 'Battery_Type' in df.columns:
        cat_cols.append('Battery_Type')
    if 'Component_Country' in df.columns:
        cat_cols.append('Component_Country')
    if 'Assembly_Country' in df.columns:
        cat_cols.append('Assembly_Country')
    
    # 优先处理包含所有分类特征的组合
    combined_templates = []
    
    if len(cat_cols) > 0:
        # 为每个分类特征组合选择模板行
        grouped = df.groupby(cat_cols)
        for name, group in grouped:
            if len(group) > 0:
                # 从每个组合中取2-3行作为模板
                n_templates = min(3, len(group))
                group_templates = group.sample(n_templates, random_state=42)
                combined_templates.append(group_templates)
        
        if combined_templates:
            template_rows = pd.concat(combined_templates)
            print(f"分层抽样选择了 {len(template_rows)} 个模板行，覆盖 {len(grouped)} 个分类特征组合")
        else:
            # 如果无法按组合抽样，则随机抽样
            template_rows = df.sample(min(10, len(df)), random_state=42)
            print(f"未找到足够的分类特征组合，随机选择了 {len(template_rows)} 个模板行")
    else:
        # 没有分类特征，随机抽样
        template_rows = df.sample(min(10, len(df)), random_state=42)
        print(f"未找到分类特征，随机选择了 {len(template_rows)} 个模板行")
    
    # ========= 2. 为每个模板行生成约束样本 =========
    for _, template_row in template_rows.iterrows():
        # 保存原始分类标签
        cat_features = {col: template_row[col] for col in cat_cols if col in template_row}
        

        original_material_emission_mapping = feature_categories['material_emission_mapping']

        for material_orig_name, emission_col in original_material_emission_mapping.items():
            # 创建一个原始物料列为零的样本
            zero_material_row = template_row.copy()

 
            if material_orig_name in zero_material_row:
                original_value = zero_material_row[material_orig_name] # 保存原始值
                zero_material_row[material_orig_name] = 0.0 

                if emission_col in zero_material_row and original_value > 1e-9: 
                    material_emission = zero_material_row[emission_col] 

                    zero_material_row[emission_col] = 0.0
                    emission_reduction = material_emission # 排放减少量

  
                    if total_emission_col in zero_material_row:
                        zero_material_row[total_emission_col] -= emission_reduction

                        zero_material_row[total_emission_col] = max(0, zero_material_row[total_emission_col])

                synthetic_samples.append(zero_material_row)
 
        
        # ========= 2.2 零电力样本 - 考虑组装国家 =========
        # 创建电力为零的样本
        zero_electricity_row = template_row.copy()
        
        # 计算原始电力总和
        electricity_sum = sum(zero_electricity_row[col] for col in electricity_cols if col in zero_electricity_row)
        

        for col in electricity_cols:
            if col in zero_electricity_row:
                zero_electricity_row[col] = 0.0
        

        for col in electricity_emission_cols:
            if col in zero_electricity_row:

                original_emission = zero_electricity_row[col]
                zero_electricity_row[col] = 0.0
                

                if total_emission_col in zero_electricity_row:
                    zero_electricity_row[total_emission_col] -= original_emission
        
        synthetic_samples.append(zero_electricity_row)
        

        zero_heat_row = template_row.copy()
        

        heat_sum = sum(zero_heat_row[col] for col in heat_cols if col in zero_heat_row)
        

        for col in heat_cols:
            if col in zero_heat_row:
                zero_heat_row[col] = 0.0
        

        for col in heat_emission_cols:
            if col in zero_heat_row:

                original_emission = zero_heat_row[col]
                zero_heat_row[col] = 0.0
                

                if total_emission_col in zero_heat_row:
                    zero_heat_row[total_emission_col] -= original_emission
        
        synthetic_samples.append(zero_heat_row)
    

    material_features = ['Battery_Type', 'Component_Country']
    material_features = [col for col in material_features if col in df.columns]
    
    if material_features:

        material_groups = df.groupby(material_features)
        
        for group_name, group_df in material_groups:
            if len(group_df) < 2:  # 跳过样本太少的组
                continue
            

            group_template = group_df.mean(numeric_only=True).to_dict()
            

            if isinstance(group_name, tuple):
                for i, feat in enumerate(material_features):
                    group_template[feat] = group_name[i]
            else:
                group_template[material_features[0]] = group_name
            

            scales = [0.001, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 1.5, 2.0]
            
            for material, emission_col in feature_categories['material_emission_mapping'].items():
                for scale in scales:
                    # 创建物料缩放样本
                    material_row = group_template.copy()
                    
                    if material in material_row:
                        # 缩放单一物料
                        original_material = material_row[material]
                        material_row[material] = original_material * scale
                        

                        if emission_col in material_row:
                            original_emission = material_row[emission_col]

                            if original_material > 0:
                                material_row[emission_col] = original_emission * scale
                            else:
                                material_row[emission_col] = 0
                            

                            if total_emission_col in material_row:
                                emission_diff = original_emission - material_row[emission_col]
                                material_row[total_emission_col] -= emission_diff
                    
                    # 将字典转换为Series并添加到样本
                    synthetic_samples.append(pd.Series(material_row))
    

    if 'Assembly_Country' in df.columns:
        energy_groups = df.groupby('Assembly_Country')
        
        for country, country_df in energy_groups:
            if len(country_df) < 2:  # 跳过样本太少的组
                continue
            

            country_template = country_df.mean(numeric_only=True).to_dict()
            country_template['Assembly_Country'] = country
            

            electricity_scales = [0.01, 0.05, 0.1, 0.2, 0.5, 0.8, 1.2, 1.5]
            
            for scale in electricity_scales:

                electricity_row = country_template.copy()
                

                original_electricity_sum = 0
                for col in electricity_cols:
                    if col in electricity_row:
                        original_electricity_sum += electricity_row[col]
                        electricity_row[col] *= scale
                
                # 调整电力排放列
                for col in electricity_emission_cols:
                    if col in electricity_row:
                        electricity_row[col] *= scale
                        

                        if total_emission_col in electricity_row:

                            electricity_row[total_emission_col] = electricity_row[total_emission_col] * (
                                1 - (1 - scale) * original_electricity_sum / 
                                sum(country_template[c] for c in electricity_cols if c in country_template)
                            )
                
                synthetic_samples.append(pd.Series(electricity_row))
            
            # 4.2 热力样本
            heat_scales = [0.01, 0.05, 0.1, 0.2, 0.5, 0.8, 1.2, 1.5]
            
            for scale in heat_scales:

                heat_row = country_template.copy()
                

                original_heat_sum = 0
                for col in heat_cols:
                    if col in heat_row:
                        original_heat_sum += heat_row[col]
                        heat_row[col] *= scale
                
                # 调整热力排放列
                for col in heat_emission_cols:
                    if col in heat_row:
                        heat_row[col] *= scale
                        
                        # 调整总排放 (如果有)
                        if total_emission_col in heat_row:
                            # 简化处理，假设总排放需要相应调整
                            heat_row[total_emission_col] = heat_row[total_emission_col] * (
                                1 - (1 - scale) * original_heat_sum / 
                                sum(country_template[c] for c in heat_cols if c in country_template)
                            )
                
                synthetic_samples.append(pd.Series(heat_row))
            
            # 4.3 电力组件独立变化样本
            for col in electricity_cols:
                for scale in [0.05, 0.2, 0.8, 2.0]:
                    # 创建独立电力组件样本
                    component_row = country_template.copy()
                    
                    if col in component_row:
                        # 只改变一个电力组件
                        original_value = component_row[col]
                        component_row[col] *= scale
                        
                        # 计算电力总变化
                        elec_change = (component_row[col] - original_value)
                        elec_total = sum(component_row[c] for c in electricity_cols if c in component_row)
                        
                        # 调整电力排放 (简化比例调整)
                        for emission_col in electricity_emission_cols:
                            if emission_col in component_row:
                                component_row[emission_col] *= (1 + elec_change / elec_total)
                                
                                # 相应调整总排放
                                if total_emission_col in component_row:
                                    component_row[total_emission_col] += (
                                        component_row[emission_col] - country_template[emission_col]
                                    )
                    
                    synthetic_samples.append(pd.Series(component_row))
    
    # ========= 5. 不同电池类型的全零输入样本 =========
    if 'Battery_Type' in df.columns:
        for battery_type in df['Battery_Type'].unique():
            # 为每种电池类型创建全零样本
            all_zero_row = template_rows.iloc[0].copy()
            all_zero_row['Battery_Type'] = battery_type
            
            # 所有物料、电力、热力、杂项都为零
            for col in material_cols + electricity_cols + heat_cols + misc_cols:
                if col in all_zero_row:
                    all_zero_row[col] = 0.0
            
            # 所有排放都为零
            for col in material_emission_cols + electricity_emission_cols + heat_emission_cols + misc_emission_cols:
                if col in all_zero_row:
                    all_zero_row[col] = 0.0
            
            # 总排放为零
            if total_emission_col in all_zero_row:
                all_zero_row[total_emission_col] = 0.0
            
            synthetic_samples.append(all_zero_row)
    
    # ========= 6. 极端情况样本 =========
    # 6.1 电力和热力极端比例样本 - 为每个组装国家
    if 'Assembly_Country' in df.columns:
        for country in df['Assembly_Country'].unique():
            country_samples = [s for s in template_rows.itertuples() 
                              if hasattr(s, 'Assembly_Country') and s.Assembly_Country == country]
            
            if not country_samples:
                continue
                
            template = pd.Series(country_samples[0]._asdict())
            if isinstance(template, pd.Series):
                template = template.drop('Index', errors='ignore')
            
            # 创建高电力低热力样本
            extreme_elec_row = template.copy()
            
            # 高电力
            for col in electricity_cols:
                if col in extreme_elec_row:
                    extreme_elec_row[col] *= 3.0
            
            # 低热力
            for col in heat_cols:
                if col in extreme_elec_row:
                    extreme_elec_row[col] *= 0.1
            
            # 调整排放
            for col in electricity_emission_cols:
                if col in extreme_elec_row:
                    extreme_elec_row[col] *= 3.0
            
            for col in heat_emission_cols:
                if col in extreme_elec_row:
                    extreme_elec_row[col] *= 0.1
            
            # 调整总排放 (简化)
            if total_emission_col in extreme_elec_row:
                # 计算电力和热力排放变化
                elec_emission_change = sum(
                    extreme_elec_row[col] - template[col] 
                    for col in electricity_emission_cols if col in extreme_elec_row
                )
                heat_emission_change = sum(
                    extreme_elec_row[col] - template[col] 
                    for col in heat_emission_cols if col in extreme_elec_row
                )
                extreme_elec_row[total_emission_col] += (elec_emission_change + heat_emission_change)
            
            synthetic_samples.append(extreme_elec_row)
            
            # 创建高热力低电力样本
            extreme_heat_row = template.copy()
            
            # 低电力
            for col in electricity_cols:
                if col in extreme_heat_row:
                    extreme_heat_row[col] *= 0.1
            
            # 高热力
            for col in heat_cols:
                if col in extreme_heat_row:
                    extreme_heat_row[col] *= 3.0
            
            # 调整排放
            for col in electricity_emission_cols:
                if col in extreme_heat_row:
                    extreme_heat_row[col] *= 0.1
            
            for col in heat_emission_cols:
                if col in extreme_heat_row:
                    extreme_heat_row[col] *= 3.0
            
            # 调整总排放 (简化)
            if total_emission_col in extreme_heat_row:
                # 计算电力和热力排放变化
                elec_emission_change = sum(
                    extreme_heat_row[col] - template[col] 
                    for col in electricity_emission_cols if col in extreme_heat_row
                )
                heat_emission_change = sum(
                    extreme_heat_row[col] - template[col] 
                    for col in heat_emission_cols if col in extreme_heat_row
                )
                extreme_heat_row[total_emission_col] += (elec_emission_change + heat_emission_change)
            
            synthetic_samples.append(extreme_heat_row)
    
    # 6.2 物料极端比例样本 - 为每种电池类型和组件国家组合
    if len(material_features) > 0:
        for group_name, group_df in material_groups:
            if len(group_df) < 2:  # 跳过样本太少的组
                continue
            
            # 使用该组的平均值作为参考
            group_template = group_df.mean(numeric_only=True).to_dict()
            
            # 添加分类特征
            if isinstance(group_name, tuple):
                for i, feat in enumerate(material_features):
                    group_template[feat] = group_name[i]
            else:
                group_template[material_features[0]] = group_name
            
            # 创建一些物料极端比例样本
            # 例如：阴极材料高，其他材料低
            if 'Cathode_active_material_1' in material_cols and 'Cathode_active_material_1' in group_template:
                extreme_cathode_row = group_template.copy()
                
                # 阴极材料高
                extreme_cathode_row['Cathode_active_material_1'] *= 3.0
                
                # 其他物料低
                for col in [c for c in material_cols if c != 'Cathode_active_material_1' and c in extreme_cathode_row]:
                    extreme_cathode_row[col] *= 0.2
                
                # 调整排放 (简化)
                for material, emission_col in feature_categories['material_emission_mapping'].items():
                    if material in extreme_cathode_row and emission_col in extreme_cathode_row:
                        if material == 'Cathode_active_material_1':
                            extreme_cathode_row[emission_col] *= 3.0
                        else:
                            extreme_cathode_row[emission_col] *= 0.2
                
                synthetic_samples.append(pd.Series(extreme_cathode_row))
            
            # 石墨高，其他材料低
            if 'graphite' in material_cols and 'graphite' in group_template:
                extreme_graphite_row = group_template.copy()
                
                # 石墨高
                extreme_graphite_row['graphite'] *= 3.0
                
                # 其他物料低
                for col in [c for c in material_cols if c != 'graphite' and c in extreme_graphite_row]:
                    extreme_graphite_row[col] *= 0.2
                
                # 调整排放 (简化)
                for material, emission_col in feature_categories['material_emission_mapping'].items():
                    if material in extreme_graphite_row and emission_col in extreme_graphite_row:
                        if material == 'graphite':
                            extreme_graphite_row[emission_col] *= 3.0
                        else:
                            extreme_graphite_row[emission_col] *= 0.2
                
                synthetic_samples.append(pd.Series(extreme_graphite_row))
    
    # 将所有样本转换为DataFrame
    synthetic_df = pd.DataFrame(synthetic_samples)
    
    
    
    # 可选：确保所有样本的总排放 >= 0
    if total_emission_col in synthetic_df.columns:
        synthetic_df = synthetic_df[synthetic_df[total_emission_col] >= 0]
    

    for material, emission_col in feature_categories['material_emission_mapping'].items():
        if material in synthetic_df.columns and emission_col in synthetic_df.columns:
            mask = synthetic_df[material] < 1e-6
            synthetic_df.loc[mask, emission_col] = 0.0
    
    print(f"生成了 {len(synthetic_df)} 个约束样本（考虑分类特征）")
    return synthetic_df

# ======================
def train_improved_models(
    X_train_processed,         
    y_emissions,                # 分项排放目标 (pandas DataFrame)
    y_total,                    # 总排放目标 (pandas Series)
    emission_cols,              # 分项排放列名列表
    feature_categories,         # 特征分类字典
    feature_names_processed,    # 【修改】处理后的特征名列表
    feature_mapping_processed,  # 【修改】处理后特征的映射
    preprocessor,               
    train_df_original_features, # 原始特征的训练集 DataFrame (用于约束生成)
    y_emissions_train_orig,     # 原始训练集的分项排放 DataFrame (用于约束生成)
    X_orig=None                 
):
    """
    训练改进的约束模型。
    【修改】使用处理后的特征（不含原始能源总量）进行训练。
    """
    print("开始训练改进的模型 (输入不含原始能源总量)...")
    print(f"输入数据 X_train_processed 形状: {X_train_processed.shape}")
    print(f"处理后特征数量: {len(feature_names_processed)}")

    # 获取预处理器输出的特征名 (这应该与 feature_names_processed 一致)
    try:
        all_processed_names = preprocessor.get_feature_names_out()
        if list(all_processed_names) != list(feature_names_processed):
             warnings.warn("传入的 feature_names_processed 与预处理器 get_feature_names_out() 不完全一致！")
             
    except Exception as e:
        warnings.warn(f"无法从预处理器获取输出特征名: {e}. 将使用传入的 feature_names_processed。")
        all_processed_names = feature_names_processed # 使用传入的

    emission_models = {}

    # --- 训练分项排放模型 ---
    for i, col in enumerate(emission_cols):
        print(f"\n--- Training model for: {col} ---")

        emission_type = None
        corresponding_feature = None # 对应的原始物料特征名
        feature_idx = -1 # 物料特征在 *处理后* 特征矩阵中的索引

        # 确定排放类型和对应原始特征 (物料)
        if col in feature_categories.get('material_emission_cols', []):
            emission_type = 'material'
            for mat_orig_name, emission_col_name in feature_categories.get('material_emission_mapping', {}).items():
                if emission_col_name == col:
                    corresponding_feature = mat_orig_name
                    break
            if corresponding_feature:
                 print(f"  类型: 物料, 对应原始特征: {corresponding_feature}")
                 # 查找转换后的特征索引 (名称通常是 "num__原始名称")
                 target_name = f"num__{corresponding_feature}"
                 try:
                     # 【关键修复】将 numpy 数组转换为列表，然后再使用 .index()
                     feature_names_list = list(feature_names_processed)
                     if target_name in feature_names_list:
                         feature_idx = feature_names_list.index(target_name) # <--- 使用列表的 index 方法
                         print(f"  找到处理后特征 '{target_name}' 在索引 {feature_idx}")
                     else:
                         warnings.warn(f"  未在处理后特征列表 feature_names_processed 中找到 '{target_name}'")
                         # 打印列表内容帮助调试
                         # print(f"    Available processed feature names: {feature_names_list}")
                 except ValueError:
                      # .index() 找不到元素时会抛出 ValueError
                      warnings.warn(f"  在处理后特征列表 feature_names_processed 中查找 '{target_name}' 时出错 (ValueError)。")
                      # print(f"    Available processed feature names: {feature_names_list}")
                 except Exception as e_find_idx:
                     # 捕获其他可能的错误
                     warnings.warn(f"  在查找处理后特征 '{target_name}' 索引时发生未知错误: {e_find_idx}")
            # ... (其他 emission_type 判断不变) ...
        elif col in feature_categories.get('electricity_emission_cols', []):
             emission_type = 'electricity'
             print("  类型: 电力")
        elif col in feature_categories.get('heat_emission_cols', []):
             emission_type = 'heat'
             print("  类型: 热力")
        # ... etc ...
        else:
            emission_type = 'unknown'

        # 分割当前模型的训练/验证数据 (使用处理后的数据)
        X_train_fold, X_val_fold, y_train_fold, y_val_fold = train_test_split(
            X_train_processed, y_emissions[col].values,
            test_size=0.2, random_state=42 + i # Use different state for each model split
        )
        print(f"  Fold 训练集形状: {X_train_fold.shape}, 验证集形状: {X_val_fold.shape}")

        # --- 物料模型约束处理 ---
        if emission_type == 'material' and corresponding_feature and feature_idx != -1:
            # ... (约束点生成逻辑不变，使用 train_df_original_features 和 preprocessor.transform) ...
            print(f"  应用物料约束 for {corresponding_feature} (处理后索引 {feature_idx})...")
            X_constraints_transformed = []
            y_constraints = []
            constraints_weight = []
            # 1. 生成零物料约束点 (在原始空间)
            print("    生成零约束点...")
            zero_material_points_orig_list = []
            added_zero_constraints = 0
            for k in range(15): # 增加零约束点的数量
                try:
                    template_orig_dict = train_df_original_features.sample(1, random_state=42+k).iloc[0].to_dict()
                    template_orig_dict[corresponding_feature] = 0.0
                    zero_material_points_orig_list.append(template_orig_dict)
                    y_constraints.append(0.0)
                    constraints_weight.append(100.0) # 进一步增加零约束权重
                    added_zero_constraints += 1
                except Exception as e:
                    warnings.warn(f"      创建零约束原始点时出错: {e}")
            print(f"      尝试添加 {added_zero_constraints} 个原始零约束点。")

            # 转换零约束点
            if zero_material_points_orig_list:
                try:
                    # 确保使用正确的列顺序 (与预处理器训练时一致)
                    df_zero_constraints_orig = pd.DataFrame(zero_material_points_orig_list, columns=preprocessor.feature_names_)
                    X_zero_constraints_transformed = preprocessor.transform(df_zero_constraints_orig)
                    X_constraints_transformed.extend(list(X_zero_constraints_transformed))
                    print(f"      成功转换并添加 {len(X_zero_constraints_transformed)} 个零约束点。")
                except Exception as e:
                    warnings.warn(f"      转换零约束点时出错: {e}")

            # 2. 生成线性比例约束点 (在原始空间)
            print("    生成线性约束点...")
            if not train_df_original_features.empty and corresponding_feature in train_df_original_features.columns:
                material_values_orig = train_df_original_features[corresponding_feature]
                emission_values_orig = y_emissions_train_orig[col]
                mask = (material_values_orig > 1e-9) & (~emission_values_orig.isna()) # 使用小阈值避免浮点误差

                if mask.sum() > 5: # 需要足够数据点计算因子
                    valid_material = material_values_orig[mask]
                    valid_emission = emission_values_orig[mask]
                    emission_factors = valid_emission / valid_material
                    # 使用 robust 统计量并处理潜在的 inf/nan
                    q1, q3 = np.nanpercentile(emission_factors, [25, 75])
                    iqr = q3 - q1
                    lower_bound = q1 - 1.5 * iqr
                    upper_bound = q3 + 1.5 * iqr
                    valid_factors = emission_factors[(emission_factors >= lower_bound) & (emission_factors <= upper_bound)]
                    if len(valid_factors) > 0:
                        avg_emission_factor = np.nanmedian(valid_factors) # 使用中位数
                        print(f"      计算得到稳健排放因子 (中位数): {avg_emission_factor:.4f}")

                        original_linear_points_list = []
                        y_constraints_linear = []
                        linear_constraints_weight = []
                        added_linear_constraints = 0

                        # 使用原始数据的百分位点作为基准，更贴近真实分布
                        percentiles = np.nanpercentile(material_values_orig[material_values_orig > 1e-9], [10, 30, 50, 70, 90])

                        for p_val in percentiles:
                           for scale in [0.5, 1.0, 1.5]: # 在百分位点附近缩放
                                for k in range(2): # 每个点加几个样本
                                    try:
                                        template_orig_dict = train_df_original_features.sample(1, random_state=int(p_val*10)+k).iloc[0].to_dict()
                                        ref_value = max(0.0, p_val * scale) # 确保非负
                                        template_orig_dict[corresponding_feature] = ref_value
                                        expected_emission = max(0.0, ref_value * avg_emission_factor)

                                        original_linear_points_list.append(template_orig_dict)
                                        y_constraints_linear.append(expected_emission)
                                        # 权重可以随 scale 变化，或固定
                                        linear_constraints_weight.append(30.0 * np.exp(-abs(scale-1.0))) # 靠近1的权重稍高
                                        added_linear_constraints += 1
                                    except Exception as e:
                                        warnings.warn(f"      创建线性约束原始点时出错 (基准={p_val}, scale={scale}): {e}")
                        print(f"      尝试添加 {added_linear_constraints} 个原始线性约束点。")

                        # 转换线性约束点
                        if original_linear_points_list:
                            try:
                                df_linear_constraints_orig = pd.DataFrame(original_linear_points_list, columns=preprocessor.feature_names_)
                                X_linear_constraints_transformed = preprocessor.transform(df_linear_constraints_orig)
                                X_constraints_transformed.extend(list(X_linear_constraints_transformed))
                                y_constraints.extend(y_constraints_linear)
                                constraints_weight.extend(linear_constraints_weight)
                                print(f"      成功转换并添加 {len(X_linear_constraints_transformed)} 个线性约束点。")
                            except Exception as e:
                                warnings.warn(f"      转换线性约束点时出错: {e}")
                    else:
                         warnings.warn(f"      去除离群值后无有效排放因子数据。")
                else:
                    warnings.warn(f"      计算排放因子的有效数据点不足 ({mask.sum()}个)。")
            else:
                warnings.warn(f"      原始训练集DataFrame为空或不包含特征'{corresponding_feature}'，跳过线性约束。")

            # 3. 合并约束数据并训练
            if X_constraints_transformed:
                print(f"  共计添加 {len(X_constraints_transformed)} 个约束点。")
                # 确保转换后的约束点维度与 X_train_fold 匹配
                X_constraints_transformed_arr = np.array(X_constraints_transformed)
                if X_constraints_transformed_arr.shape[1] != X_train_fold.shape[1]:
                     raise ValueError(f"约束点维度 ({X_constraints_transformed_arr.shape[1]}) 与训练数据维度 ({X_train_fold.shape[1]}) 不匹配!")

                X_train_constrained = np.vstack([X_train_fold, X_constraints_transformed_arr])
                y_train_constrained = np.append(y_train_fold, y_constraints)
                sample_weights_orig = np.ones(len(X_train_fold))
                combined_sample_weights = np.concatenate([sample_weights_orig, np.array(constraints_weight)])
                print(f"  约束后训练集形状: {X_train_constrained.shape}")

                # 超参数优化 (使用带约束权重的数据)
                X_train_opt, X_val_opt, y_train_opt, y_val_opt, weights_opt, _ = \
                    train_test_split(X_train_constrained, y_train_constrained, combined_sample_weights,
                                     test_size=0.2, random_state=42 + i)
                print("  开始超参数优化 (带约束)...")
                best_params = optimize_hyperparameters(
                    X_train_opt, y_train_opt, X_val_opt, y_val_opt,
                    sample_weights=weights_opt,
                    feature_mapping=feature_mapping_processed, # 【修改】使用处理后特征的映射
                    feature_idx=feature_idx, # 约束特征在处理后矩阵的索引
                    emission_type=emission_type, n_trials=30
                )

                # 训练最终模型
                print("  使用优化参数训练最终模型...")
                model = lgb.LGBMRegressor(**best_params, random_state=42)
                model.fit(
                    X_train_constrained, y_train_constrained,
                    sample_weight=combined_sample_weights,
                    eval_set=[(X_val_fold, y_val_fold)], # 使用当前 fold 的验证集
                    eval_metric='rmse',
                    callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False), lgb.log_evaluation(period=0)]
                )
            else:
                # 没有约束点生成，执行普通训练
                # ... (代码同前, 但使用 X_train_fold, X_val_fold, y_train_fold, y_val_fold) ...
                print("  未生成有效约束点，执行普通训练流程...")
                best_params = optimize_hyperparameters(
                    X_train_fold, y_train_fold, X_val_fold, y_val_fold,
                    sample_weights=np.ones(len(X_train_fold)),
                    feature_mapping=feature_mapping_processed, #【修改】
                    feature_idx=feature_idx,
                    emission_type=emission_type, n_trials=30
                )
                model = lgb.LGBMRegressor(**best_params, random_state=42)
                model.fit( X_train_fold, y_train_fold,
                          eval_set=[(X_val_fold, y_val_fold)],
                          eval_metric='rmse',
                          callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False), lgb.log_evaluation(period=0)])


            # 存储元数据
            model.emission_type = emission_type
            model.corresponding_feature_name = corresponding_feature
            model.feature_idx = feature_idx # 存储处理后的索引
            model.material_zero_check = True

            model.feature_names_ = feature_names_processed[:] # 使用副本
            model.feature_mapping_ = feature_mapping_processed.copy()

    
        else:

             print(f"  执行标准训练流程 for {emission_type} model...")
             best_params = optimize_hyperparameters(
                 X_train_fold, y_train_fold, X_val_fold, y_val_fold,
                 sample_weights=np.ones(len(X_train_fold)),
                 feature_mapping=feature_mapping_processed, #【修改】
                 emission_type=emission_type,
                 n_trials=30
             )
             model = lgb.LGBMRegressor(**best_params, random_state=42)
             model.fit(X_train_fold, y_train_fold,
                          eval_set=[(X_val_fold, y_val_fold)],
                          eval_metric='rmse',
                          callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False), lgb.log_evaluation(period=0)])

             # 存储元数据
             model.emission_type = emission_type
             model.corresponding_feature_name = None
             model.feature_idx = -1
             model.material_zero_check = False

             model.feature_names_ = feature_names_processed[:]
             model.feature_mapping_ = feature_mapping_processed.copy()

        emission_models[col] = model
        print(f"--- 模型 {col} 训练完成 ---")



    print("\n--- Training Total Emission Ensemble Model ---")


    print("  生成分项排放预测 (基于处理后特征)...")
    emission_preds_list = []

    for col_pred in emission_cols:
        if col_pred not in emission_models:
             warnings.warn(f"分项模型 '{col_pred}' 未成功训练，集成特征中其预测将为0。")
             emission_preds_list.append(np.zeros((X_train_processed.shape[0], 1)))
             continue
        model_pred = emission_models[col_pred]
        pred = model_pred.predict(X_train_processed) 

        # 应用零约束检查 (基于处理后特征的索引)
        if getattr(model_pred, 'material_zero_check', False) and getattr(model_pred, 'feature_idx', -1) != -1:
            f_idx = model_pred.feature_idx
            if 0 <= f_idx < X_train_processed.shape[1]:
                 zero_material_mask = np.abs(X_train_processed[:, f_idx]) < 1e-6
                 pred[zero_material_mask] = 0.0
            # else: warnings.warn(...)

        pred = np.maximum(pred, 0)
        emission_preds_list.append(pred.reshape(-1, 1))

    if not emission_preds_list:
         raise ValueError("未能生成任何分项排放预测，无法训练集成模型。")

    emission_preds = np.hstack(emission_preds_list)
    print(f"  分项预测形状: {emission_preds.shape}")


    components_sum = np.sum(emission_preds, axis=1, keepdims=True)


    X_ensemble = np.hstack([X_train_processed, emission_preds, components_sum])


    try:

        feature_names_processed_list = list(feature_names_processed)

        ensemble_feature_names = feature_names_processed_list + emission_cols + ['Components_Sum']

    except TypeError as e_list:
         print(f"创建 ensemble_feature_names 时出错：确保 feature_names_processed 和 emission_cols 是类似列表的结构。错误：{e_list}")
         # 可以选择抛出异常或设置默认值
         raise ValueError("无法构建集成特征名称列表") from e_list

    print(f"  集成模型输入特征形状: {X_ensemble.shape}")
    print(f"  集成模型特征名数量: {len(ensemble_feature_names)}") # 打印数量以检查

    # 再次检查特征数量是否匹配
    if X_ensemble.shape[1] != len(ensemble_feature_names):
         warnings.warn(f"集成模型特征数量 ({X_ensemble.shape[1]}) 与预期名称数量 ({len(ensemble_feature_names)}) 严重不匹配！检查列表拼接过程。")
    print("  分割集成模型数据...")
    X_train_ens, X_val_ens, y_train_ens, y_val_ens = train_test_split(
        X_ensemble, y_total.values,
        test_size=0.2, random_state=42
    )
    print(f"  集成训练集: {X_train_ens.shape}, 集成验证集: {X_val_ens.shape}")

    ensemble_params = optimize_hyperparameters(
        X_train_ens, y_train_ens, X_val_ens, y_val_ens,
        sample_weights=np.ones(len(X_train_ens)),
        feature_mapping=feature_mapping_processed, 
        emission_type='total', n_trials=30
    )


    total_model_ensemble = lgb.LGBMRegressor(**ensemble_params, random_state=42)
    total_model_ensemble.fit(
        X_train_ens, y_train_ens,
        eval_set=[(X_val_ens, y_val_ens)],
        eval_metric='rmse',
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False), lgb.log_evaluation(period=0)]
    )


    total_model_ensemble.ensemble_feature_names = ensemble_feature_names
    total_model_ensemble.feature_mapping_ = feature_mapping_processed.copy() # 存储处理后特征映射

    print("--- 所有模型训练完成 ---")
    return emission_models, total_model_ensemble

# ======================
def predict_with_improved_constraints(input_data, emission_models, #【移除】 total_model_ensemble
                                     preprocessor, emission_cols, feature_categories):
    """
  
    """
    try:

        print("\n--- 开始使用改进约束进行预测 (分项和模式, 无原始总量输入) ---")
        if not hasattr(preprocessor, 'feature_names_') or not preprocessor.feature_names_:
             raise ValueError("预处理器缺少 'feature_names_' (原始输入列名) 属性。")
        expected_features = preprocessor.feature_names_ # 预处理器期望的原始输入列
        print(f"  预处理器期望 {len(expected_features)} 个原始特征。")

        full_input_dict = {}
        missing_features = []
        for feat in expected_features:
            if feat in input_data:
                full_input_dict[feat] = input_data[feat]
            else:
                full_input_dict[feat] = np.nan # 预处理器内部的 imputer 会处理
                missing_features.append(feat)

        if missing_features:
            print(f"  输入数据缺少以下特征，将由预处理器插补: {missing_features}")

        df_input = pd.DataFrame([full_input_dict], columns=expected_features) # 使用原始列顺序

        # --- 应用预处理器 ---
        print("  应用预处理器...")
        try:
            X_processed = preprocessor.transform(df_input) # 得到处理后的特征矩阵
            print(f"  处理后特征形状: {X_processed.shape}")
            # 验证处理后维度是否与模型预期一致 (可选)
            # first_model = next(iter(emission_models.values()))
            # expected_dim = len(getattr(first_model, 'feature_names_', []))
            # if expected_dim > 0 and X_processed.shape[1] != expected_dim:
            #    warnings.warn(f"处理后特征维度 ({X_processed.shape[1]}) 与模型预期 ({expected_dim}) 不符。")

        except Exception as e_transform:
             print(f"  预处理转换过程中出错: {e_transform}")
             import traceback
             traceback.print_exc()
             return {"total_emission": None, "emission_breakdown": {}, "error": f"预处理失败: {e_transform}"}



        # --- 预测各分项排放 (使用 X_processed) ---
        print("  预测各排放分量...")
        emission_values = {}
        emission_array = []
        original_values = df_input.iloc[0].to_dict() # 保留原始输入值用于约束检查

        for col, model in emission_models.items():
            try:
                # 【修改】直接使用处理后的 X_processed 进行预测
                pred = model.predict(X_processed)[0]
            except Exception as e_pred_comp:
                 print(f"  错误：预测分项 '{col}' 时出错: {e_pred_comp}")
                 emission_values[col] = 0.0
                 emission_array.append(0.0)
                 continue


            if getattr(model, 'material_zero_check', False):
                material_orig_name = getattr(model, 'corresponding_feature_name', None)
                if material_orig_name:

                     original_mat_value = original_values.get(material_orig_name, np.nan)
                     if not pd.isna(original_mat_value) and abs(original_mat_value) < 1e-6:
                         pred = 0.0
                         print(f"  约束应用 (物料): 将 {col} 设为 0 (基于原始输入 '{material_orig_name}' 为零)。")


            emission_type = getattr(model, 'emission_type', None)
            if emission_type == 'electricity':
                 all_orig_elec_zero = True
                 any_orig_elec_provided = False
                 for e_col in feature_categories.get('electricity_cols', []):
                      val = original_values.get(e_col, np.nan) # 检查原始输入值
                      if not pd.isna(val):
                           any_orig_elec_provided = True
                           if abs(val) >= 1e-6:
                               all_orig_elec_zero = False
                               break
                 if any_orig_elec_provided and all_orig_elec_zero:
                      pred = 0.0
                      print(f"  约束应用 (电力): 将 {col} 设为 0 (基于所有原始电力输入为零)。")
            elif emission_type == 'heat':
                 all_orig_heat_zero = True
                 any_orig_heat_provided = False
                 for h_col in feature_categories.get('heat_cols', []):
                      val = original_values.get(h_col, np.nan) # 检查原始输入值
                      if not pd.isna(val):
                          any_orig_heat_provided = True
                          if abs(val) >= 1e-6:
                              all_orig_heat_zero = False
                              break
                 if any_orig_heat_provided and all_orig_heat_zero:
                      pred = 0.0
                      print(f"  约束应用 (热力): 将 {col} 设为 0 (基于所有原始热力输入为零)。")


            # 确保非负 (不变)
            final_pred = max(0.0, pred)
            emission_values[col] = final_pred
            emission_array.append(final_pred)
        print("  各排放分量预测完成。")

        # --- 计算总排放 (使用分项之和 - 不变) ---
        print("  计算总排放 (通过分项预测之和)...")
        components_sum = np.sum(emission_array)
        final_total_emission = max(0.0, components_sum)
        print(f"  分项预测之和: {components_sum:.4f}")
        print(f"  最终总排放 (非负): {final_total_emission:.4f}")


        all_relevant_inputs_zero_or_nan = True
        relevant_cols_for_zero_check = feature_categories.get('material_cols', []) + \
                                       feature_categories.get('electricity_cols', []) + \
                                       feature_categories.get('heat_cols', []) + \
                                       feature_categories.get('misc_cols', [])
        any_relevant_input_provided = False
        for col_check in relevant_cols_for_zero_check:
             val = original_values.get(col_check, np.nan) # 使用原始值检查
             if not pd.isna(val):
                 any_relevant_input_provided = True
                 if abs(val) >= 1e-6:
                     all_relevant_inputs_zero_or_nan = False
                     break

        # 如果所有提供的相关输入都接近零，或者根本没提供任何相关输入，则总排放为零
        if all_relevant_inputs_zero_or_nan:
 
            all_nan = all(pd.isna(original_values.get(col_check, np.nan)) for col_check in relevant_cols_for_zero_check)
            if any_relevant_input_provided or all_nan: # If inputs were provided AND they were all zero, OR if no relevant inputs were provided at all
                print("  最终约束应用: 将总排放设为 0 (所有相关原始输入均为 0 或缺失)。")
                final_total_emission = 0.0 # Override sum


        print("--- 预测完成 ---")
        return {
            "total_emission": final_total_emission,
            "emission_breakdown": emission_values
        }

    except Exception as e:
        print(f"预测函数执行失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return {
            "total_emission": None,
            "emission_breakdown": {},
            "error": str(e)
        }
# ======================
# 模型评估函数
def predict_test_set_row_by_row(test_df, emission_models, 
                                preprocessor, emission_cols, feature_categories,
                                features_to_keep=None):
    """
   
    """
    all_total_preds = []
    all_breakdown_preds = [] # 存储每个样本的分项排放字典
    target_col = feature_categories['total_emission_col']

    print(f"\n--- 开始逐行预测测试集 ({len(test_df)} 个样本) ---")
    if features_to_keep:
        print(f"  将模拟仅使用以下特征进行输入: {features_to_keep}")
        # 验证保留的特征是否合理 (至少包含分类特征)
        cat_cols_in_df = [col for col in ['Battery_Type', 'Component_Country', 'Assembly_Country'] if col in test_df.columns]
        missing_required = [col for col in cat_cols_in_df if col not in features_to_keep]
        if missing_required:
            warnings.warn(f"指定的 'features_to_keep' 缺少必要的分类特征: {missing_required}。这可能导致预测不准确。建议始终包含分类特征。")


    # 使用 tqdm 显示进度条
    for index, row in tqdm(test_df.iterrows(), total=len(test_df), desc="预测进度"):
        # 1. 将行转换为字典
        input_dict_full = row.to_dict()


        if features_to_keep:
            input_dict = {k: v for k, v in input_dict_full.items() if k in features_to_keep}
            # 确保必要的分类特征被保留（如果它们在原始行中存在）
            for cat_col in ['Battery_Type', 'Component_Country', 'Assembly_Country']:
                 if cat_col in input_dict_full and cat_col not in input_dict:
                      # 如果分类特征存在于原始数据但没被保留，可能需要加回去，取决于你的策略
                      # input_dict[cat_col] = input_dict_full[cat_col]
                      pass # 或者保持不变，让预测函数处理潜在的缺失分类特征（如果预处理器能处理）
        else:
            input_dict = input_dict_full

        # 3. 从输入字典中移除目标列和排放列（预测函数不应看到它们）
        input_dict.pop(target_col, None)
        for col in emission_cols:
            input_dict.pop(col, None)

        # 4. 调用单样本预测函数
        try:
            # 调用你修改过的预测函数
            prediction = predict_with_improved_constraints(
                input_dict, # 传递当前行的（可能部分的）特征字典
                emission_models,
                
                preprocessor,
                emission_cols,
                feature_categories
            )

            # 5. 收集结果
            if prediction and "error" not in prediction:
                all_total_preds.append(prediction.get('total_emission', np.nan)) # 使用 .get 以防键不存在
                all_breakdown_preds.append(prediction.get('emission_breakdown', {}))
            else:
                # 处理预测错误
                print(f"  警告: 测试样本索引 {index} 预测失败。错误: {prediction.get('error', '未知错误')}")
                all_total_preds.append(np.nan) # 使用 NaN 标记失败
                # 添加一个包含 NaN 的分项字典，以保持结构一致性
                all_breakdown_preds.append({col: np.nan for col in emission_cols})

        except Exception as e_row_pred:
            print(f"  严重错误: 测试样本索引 {index} 预测时发生异常: {e_row_pred}")
            traceback.print_exc()
            all_total_preds.append(np.nan)
            all_breakdown_preds.append({col: np.nan for col in emission_cols})


    # 6. 转换为 NumPy 数组和 DataFrame
    total_preds_array = np.array(all_total_preds)
    # 确保 breakdown_preds_df 的列顺序与 emission_cols 一致
    breakdown_preds_df = pd.DataFrame(all_breakdown_preds, columns=emission_cols)

    print("--- 逐行预测完成 ---")
    return total_preds_array, breakdown_preds_df
# ======================
def evaluate_models(X, y_emissions, y_total, emission_models, total_model_ensemble, emission_cols, feature_categories, feature_names, dataset_type='test'):
    """评估模型性能"""
    try:
        # 评估分项排放模型
        for i, col in enumerate(emission_cols):
            model = emission_models[col]
            y_true = y_emissions.iloc[:, i]
            
            # 预测
            y_pred = model.predict(X)
            
            # 物料模型需要额外处理
            if hasattr(model, 'material_zero_check') and model.material_zero_check:
                feature_idx = model.feature_idx
                # 找出物料为0的样本
                zero_material_mask = np.abs(X[:, feature_idx]) < 1e-6
                # 将对应排放设为0
                y_pred[zero_material_mask] = 0.0
                
            r2 = r2_score(y_true, y_pred)
            mae = mean_absolute_error(y_true, y_pred)
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            print(f"{col}:")
            print(f"  R² Score: {r2:.4f}")
            print(f"  MAE: {mae:.4f}")
            print(f"  RMSE: {rmse:.4f}")
        
        # 评估集成模型
        emission_preds = []
        for col in emission_cols:
            model = emission_models[col]
            
            # 预测
            pred = model.predict(X)
            
            # 物料模型需要额外处理
            if hasattr(model, 'material_zero_check') and model.material_zero_check:
                feature_idx = model.feature_idx
                # 找出物料为0的样本
                zero_material_mask = np.abs(X[:, feature_idx]) < 1e-6
                # 将对应排放设为0
                pred[zero_material_mask] = 0.0
                
            emission_preds.append(pred)
        
        emission_preds = np.column_stack(emission_preds)

        components_sum = np.sum(emission_preds, axis=1).reshape(-1, 1)
        X_ensemble = np.hstack([X, emission_preds, components_sum])
        y_pred_ensemble = total_model_ensemble.predict(X_ensemble)
        
        r2_ensemble = r2_score(y_total, y_pred_ensemble)
        mae_ensemble = mean_absolute_error(y_total, y_pred_ensemble)
        rmse_ensemble = np.sqrt(mean_squared_error(y_total, y_pred_ensemble))
        print("\nTotal Emissions (Ensemble):")
        print(f"  R² Score: {r2_ensemble:.4f}")
        print(f"  MAE: {mae_ensemble:.4f}")
        print(f"  RMSE: {rmse_ensemble:.4f}")
        
        # 评估分项预测值之和与实际总量的一致性
        y_pred_sum = np.sum(emission_preds, axis=1)
        consistency_r2 = r2_score(y_total, y_pred_sum)
        consistency_mae = mean_absolute_error(y_total, y_pred_sum)
        consistency_rmse = np.sqrt(mean_squared_error(y_total, y_pred_sum))
        print("\nTotal Emissions (Sum of Components):")
        print(f"  R² Score: {consistency_r2:.4f}")
        print(f"  MAE: {consistency_mae:.4f}")
        print(f"  RMSE: {consistency_rmse:.4f}")
        plot_actual_vs_predicted(y_total, y_pred_ensemble, 'Total_Emissions_Ensemble')
        plot_actual_vs_predicted(y_total, y_pred_sum, 'Total_Emissions_Sum')
        def plot_residuals(y_true, y_pred, title, dataset_type='test'):
            residuals = y_true - y_pred
            plt.figure(figsize=(10, 6))
            sns.scatterplot(x=y_pred, y=residuals, alpha=0.6)
            plt.axhline(0, color='r', linestyle='--')
            plt.xlabel("Predicted Values")
            plt.ylabel("Residuals")
            plt.title(f"Residual Plot - {title}")
            plt.grid(True)
            plt.savefig(f'residuals_{title}.png')
            plt.close()
        plot_residuals(y_total, y_pred_ensemble, 'Total_Emissions_Ensemble', dataset_type)
        plot_actual_and_predicted_vs_index(y_total, y_pred_ensemble, 'Total_Emissions_Ensemble')
        plot_actual_and_predicted_vs_index(y_total, y_pred_sum, 'Total_Emissions_Sum')
        # 2. 分项排放预测分布对比
        for i, col in enumerate(emission_cols):
            model = emission_models[col]
            y_pred = model.predict(X)
            
            plt.figure(figsize=(10, 6))
            sns.histplot(y_pred, kde=True, label='Predicted', color='blue', alpha=0.5)
            sns.histplot(y_emissions.iloc[:, i], kde=True, label='Actual', color='orange', alpha=0.5)
            plt.title(f"Distribution Comparison - {col}")
            plt.xlabel("Emission Value")
            plt.legend()
            plt.savefig(f'distribution_{col}.png')
            plt.close()
        # 3. 总模型特征重要性分析
        # --- 检查模型是否具有重要性数组 和 它自己保存的特征名列表 ---
        if hasattr(total_model_ensemble, 'feature_importances_') and \
           hasattr(total_model_ensemble, 'ensemble_feature_names'):
            try:
                importance = total_model_ensemble.feature_importances_
                # --- 修正：直接从模型获取训练时使用的特征名列表 ---
                ensemble_feature_names = total_model_ensemble.ensemble_feature_names

                # --- 修正：验证长度是否与模型内部存储的列表匹配 ---
                if len(ensemble_feature_names) == len(importance):
                    # 取前 N 个重要特征 (逻辑不变)
                    top_n_feat = 20
                    indices = np.argsort(importance)[-top_n_feat:]
                    plt.figure(figsize=(12, max(6, top_n_feat * 0.4)))
                    plt.barh(range(len(indices)), importance[indices], align='center')
                    # --- 修正：使用模型自带的特征名列表获取标签 ---
                    plt.yticks(range(len(indices)), [ensemble_feature_names[i] for i in indices])
                    plt.xlabel("Feature Importance (LGBM Gain/Split)")
                    plt.title(f"Top {top_n_feat} Important Features for Ensemble Model") # 修正标题
                    plt.tight_layout()
                    plt.savefig('total_emission_feature_importance_ensemble.png')
                    plt.close()
                else:
                    # --- 修正：警告信息更准确 ---
                    warnings.warn(f"集成模型特征重要性数量 ({len(importance)}) 与模型内部存储的特征名列表长度 ({len(ensemble_feature_names)}) 不匹配。跳过绘图。")
                    # (可以添加打印语句帮助调试)
                    # print(f"  Importance array length: {len(importance)}")
                    # print(f"  Stored ensemble_feature_names length: {len(ensemble_feature_names)}")

            except Exception as e_imp:
                print(f"绘制集成模型特征重要性时出错: {e_imp}")
        # --- 添加一个elif来处理模型没有保存特征名的情况 ---
        elif not hasattr(total_model_ensemble, 'ensemble_feature_names'):
             warnings.warn("集成模型缺少 'ensemble_feature_names' 属性，无法绘制特征重要性图。请确保训练时已保存此属性。")
        # ===================== 可视化代码修改结束 ====================
        # ===================== 新增可视化代码块结束 ====================
        # 绘制残差图
        residuals_sum = y_total - y_pred_sum
        plt.figure(figsize=(10, 6))
        sns.histplot(residuals_sum, kde=True)
        plt.title('Residual Distribution (Based on Sum of Components')
        plt.xlabel('Residuals (Actual Total - Sum of Predicted Components')
        plt.savefig('residual_distribution_sum.png')
        plt.close()
        return {
            'ensemble': (r2_ensemble, mae_ensemble, rmse_ensemble),
            'sum': (consistency_r2, consistency_mae, consistency_rmse)
        }

    
    except Exception as e:
        print(f"评估模型时发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return {
            'ensemble': (None, None, None),
            'sum': (None, None, None),
            'error': str(e)
        }




from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import traceback



def cross_validate_with_improved_constraints(df, target_col, emission_cols, cat_cols, num_cols,
                                           feature_categories, n_splits=5):
    """
   
    """
    try:
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

        # 用于存储每折结果的列表
        cv_fold_results = {
            'ensemble_r2': [], 'sum_r2': [],
            'ensemble_mae': [], 'sum_mae': [],
            'ensemble_rmse': [], 'sum_rmse': []
        }
        all_feature_names_processed = [] # 存储处理后的特征名，检查一致性

        for fold, (train_idx, val_idx) in enumerate(kf.split(df)):
            print(f"\n--- 评估交叉验证折 {fold+1}/{n_splits} ---")

            # 1. 分割当前折叠的训练集和验证集
            train_df_fold = df.iloc[train_idx].copy()
            val_df_fold = df.iloc[val_idx].copy()
            print(f"  Fold {fold+1}: Train size={len(train_df_fold)}, Validation size={len(val_df_fold)}")

            # 2. 基于当前折叠的训练集生成约束样本
            print("  生成约束样本...")
            synthetic_df_fold = generate_constraint_samples(train_df_fold, feature_categories)
            train_df_augmented_fold = pd.concat([train_df_fold, synthetic_df_fold], ignore_index=True)
            print(f"  增强后训练集大小: {train_df_augmented_fold.shape[0]}")

            # 3. 预处理增强后的训练数据 (拟合 preprocessor_fold)
            print("  预处理训练数据 (拟合预处理器)...")
            # preprocess_data 现在统一处理包含能量总量的 num_cols
            X_train_fold, y_emissions_train_fold, y_total_train_fold, preprocessor_fold, feature_names_processed_fold = preprocess_data(
                train_df_augmented_fold, target_col, emission_cols, cat_cols, num_cols, feature_categories
            )
            all_feature_names_processed.append(feature_names_processed_fold)
            print(f"  处理后训练特征形状: {X_train_fold.shape}")


            train_df_original_features_fold = train_df_fold.drop(columns=emission_cols + [target_col], errors='ignore')
            y_emissions_train_orig_fold = train_df_fold[emission_cols]

            if hasattr(preprocessor_fold, 'feature_mapping_'):
                feature_mapping_fold = preprocessor_fold.feature_mapping_
            else:
                warnings.warn(f"Fold {fold+1} preprocessor missing 'feature_mapping_'. Creating temporary one.")

                feature_mapping_fold = {name: i for i, name in enumerate(feature_names_processed_fold)}

            print("  训练模型...")
            try:
                emission_models_fold, total_model_ensemble_fold = train_improved_models(
                    X_train_fold,                 # 处理后的训练特征 (已增强)
                    y_emissions_train_fold,       # 对应的分项目标 (已增强)
                    y_total_train_fold,           # 对应的总量目标 (已增强)
                    emission_cols,                # 排放列名列表
                    feature_categories,           # 特征分类字典
                    feature_names_processed_fold, # 当前折叠预处理后的特征名
                    feature_mapping_fold,         # 当前折叠预处理器的特征映射
                    preprocessor_fold,            # 在当前折叠增强数据上拟合的预处理器
                    train_df_original_features_fold, # <<<--- 已传递: 原始训练特征 (增强前)
                    y_emissions_train_orig_fold   
                )
                print("  模型训练完成。")
            except Exception as train_err:
                 print(f"  错误：在 Fold {fold+1} 训练模型期间出错: {train_err}")
                 traceback.print_exc()
                 warnings.warn(f"由于训练错误，跳过 Fold {fold+1} 的评估。")
                 for key in cv_fold_results: cv_fold_results[key].append(np.nan)
                 continue 



            print("  预处理验证数据...")
            # 获取预处理器期望的原始特征列顺序
            expected_cols_val = preprocessor_fold.feature_names_
            # 确保验证集包含所有列，并按正确顺序排列
            missing_cols_val = [col for col in expected_cols_val if col not in val_df_fold.columns]
            if missing_cols_val:
                warnings.warn(f"Fold {fold+1} 验证集缺少预处理器期望的列: {missing_cols_val}. 尝试填充NaN.")
                for col in missing_cols_val:
                    val_df_fold[col] = np.nan # 填充 NaN，让预处理器内部的插补器处理

            try:
                # 按 preprocessor 训练时的顺序选择列
                X_val_orig_for_transform = val_df_fold[expected_cols_val]

                # 使用拟合好的预处理器转换验证集特征
                X_val_processed_fold = preprocessor_fold.transform(X_val_orig_for_transform)

                # 直接使用处理后的特征，不再添加原始总和
                X_val_fold = X_val_processed_fold  

                print(f"  处理后验证特征形状: {X_val_fold.shape}") 

            except Exception as e_transform:
                print(f"  错误：转换 Fold {fold+1} 验证数据时出错: {e_transform}")
                print("    验证集列:", val_df_fold.columns.tolist())
                print("    期望列:", expected_cols_val)
                warnings.warn(f"由于验证数据处理错误，跳过 Fold {fold+1} 的评估。")
                for key in cv_fold_results: cv_fold_results[key].append(np.nan)
                continue # 跳到下一个折叠


            y_emissions_val_fold = val_df_fold[emission_cols]
            y_total_val_fold = val_df_fold[target_col]

            # 6. 在验证集上评估模型性能
            print("  评估模型...")
            try:
                emission_preds_val_list = []
                for col in emission_cols:
                    if col not in emission_models_fold:
                        warnings.warn(f"Fold {fold+1} 评估跳过分项 '{col}'：模型未训练成功。")
                        pred_shape = (X_val_fold.shape[0], 1)
                        emission_preds_val_list.append(np.zeros(pred_shape)) 
                        continue

                    model = emission_models_fold[col]
                    pred = model.predict(X_val_fold) 

                    # 应用物料零约束检查 (基于 X_val_fold 特征)
                    if getattr(model, 'material_zero_check', False) and getattr(model, 'feature_idx', -1) != -1:
                        f_idx = model.feature_idx
                        if 0 <= f_idx < X_val_fold.shape[1]:
                            # 查找处理后特征矩阵中对应索引的列
                            zero_mask_val = np.abs(X_val_fold[:, f_idx]) < 1e-6
                            pred[zero_mask_val] = 0.0
                        else:
                            warnings.warn(f"Fold {fold+1} 评估 {col}: 无效的 feature_idx ({f_idx})")

                    pred = np.maximum(pred, 0) # 确保非负
                    emission_preds_val_list.append(pred.reshape(-1, 1))

                if len(emission_preds_val_list) != len(emission_cols):
                     warnings.warn(f"Fold {fold+1}: 部分分项预测失败，求和结果可能不准确。")

                emission_preds_val = np.hstack(emission_preds_val_list)
                components_sum_val = np.sum(emission_preds_val, axis=1, keepdims=True)


                X_ensemble_val_fold = np.hstack([X_val_fold, emission_preds_val, components_sum_val])


                expected_ensemble_features = len(getattr(total_model_ensemble_fold, 'ensemble_feature_names', []))
                if expected_ensemble_features > 0 and X_ensemble_val_fold.shape[1] != expected_ensemble_features:
                     warnings.warn(f"Fold {fold+1} 评估: 集成特征数量 ({X_ensemble_val_fold.shape[1]}) 与模型训练时不符 ({expected_ensemble_features})! 检查特征构建过程。")

                     if abs(X_ensemble_val_fold.shape[1] - expected_ensemble_features) > 5: # 任意阈值
                         raise ValueError("显著的集成特征数量不匹配，停止此折叠评估。")

                # 预测总量
                y_pred_ensemble_val = total_model_ensemble_fold.predict(X_ensemble_val_fold)
                y_pred_ensemble_val = np.maximum(y_pred_ensemble_val, 0) # 确保非负
                y_pred_sum_val = components_sum_val.flatten() # 分项之和

                # 计算性能指标
                ensemble_r2 = r2_score(y_total_val_fold, y_pred_ensemble_val)
                sum_r2 = r2_score(y_total_val_fold, y_pred_sum_val)
                ensemble_mae = mean_absolute_error(y_total_val_fold, y_pred_ensemble_val)
                sum_mae = mean_absolute_error(y_total_val_fold, y_pred_sum_val)
                ensemble_rmse = np.sqrt(mean_squared_error(y_total_val_fold, y_pred_ensemble_val))
                sum_rmse = np.sqrt(mean_squared_error(y_total_val_fold, y_pred_sum_val))

                # 存储当前折叠的结果
                cv_fold_results['ensemble_r2'].append(ensemble_r2)
                cv_fold_results['sum_r2'].append(sum_r2)
                cv_fold_results['ensemble_mae'].append(ensemble_mae)
                cv_fold_results['sum_mae'].append(sum_mae)
                cv_fold_results['ensemble_rmse'].append(ensemble_rmse)
                cv_fold_results['sum_rmse'].append(sum_rmse)

                print(f"  Fold {fold+1} 评估结果: Ensemble R2={ensemble_r2:.4f}, Sum R2={sum_r2:.4f}, Ensemble MAE={ensemble_mae:.4f}")

            except Exception as e_eval:
                 print(f"  错误：评估 Fold {fold+1} 时出错: {e_eval}")
                 traceback.print_exc()
                 warnings.warn(f"跳过 Fold {fold+1} 的评估指标。")
                 # 为此折叠的指标追加 NaN
                 for key in cv_fold_results: cv_fold_results[key].append(np.nan)
                 continue # 继续下一个折叠

        if all_feature_names_processed: # 确保列表不为空
            try:
                first_fold_names = tuple(sorted(all_feature_names_processed[0]))
                consistent = all(tuple(sorted(names)) == first_fold_names for names in all_feature_names_processed[1:])
                if consistent:
                     print("\n交叉验证各折叠产生的处理后特征名一致。")
                else:
                     warnings.warn("交叉验证各折叠产生的处理后特征名列表不完全一致，请检查预处理流程！")

            except IndexError:
                 warnings.warn("无法执行特征名一致性检查（列表为空或访问错误）。")
        else:
             warnings.warn("未能收集到任何折叠的处理后特征名。")



        cv_summary = {}
        print("\n--- 交叉验证总体结果 ---")
        all_metrics_valid = True
        for metric_name, scores in cv_fold_results.items():
            valid_scores = [s for s in scores if np.isfinite(s)] # 过滤掉 NaN 或 Inf
            if valid_scores:
                mean_score = np.mean(valid_scores)
                std_score = np.std(valid_scores)
                cv_summary[f'{metric_name}_mean'] = mean_score
                cv_summary[f'{metric_name}_std'] = std_score
                print(f"  {metric_name}: {mean_score:.4f} ± {std_score:.4f} ({len(valid_scores)} 个有效折叠)")
            else:
                print(f"  {metric_name}: N/A (无有效评分)")
                cv_summary[f'{metric_name}_mean'] = np.nan
                cv_summary[f'{metric_name}_std'] = np.nan
                all_metrics_valid = False

        if not all_metrics_valid:
             warnings.warn("部分交叉验证指标无法计算，请检查各折叠的执行情况和错误信息。")

        # --- 返回包含每折结果和汇总统计的字典 ---
        return {
            'fold_results': cv_fold_results, # 包含每个指标的列表
            'summary': cv_summary           
        }

    except Exception as e:
        print(f"交叉验证函数顶层发生严重错误: {str(e)}")
        traceback.print_exc()
        # 返回包含错误信息的字典
        return {'error': f"顶层交叉验证错误: {str(e)}"}
# ======================
# 特征重要性分析函数
# ======================
def analyze_feature_importance(feature_names_processed, emission_models, emission_cols): # 重命名输入参数更清晰
    """
    分析特征重要性 (基于处理后的特征)
    Args:
        feature_names_processed (list): 预处理后的特征名称列表。
        emission_models (dict): 训练好的分项模型。
        emission_cols (list): 排放列名。
    """
    try:
        # --- 修正：不再添加原始总和名称 ---
        # feature_names_with_energy = feature_names + [...] # <--- 删除此行

        # 分析分项排放模型的特征重要性
        for col, model in emission_models.items():
            print(f"\n特征重要性 - {col}:")

            if not hasattr(model, 'feature_importances_'):
                print(f"  模型 {col} 没有 feature_importances_ 属性，跳过。")
                continue

            importance = model.feature_importances_

            # 检查特征名数量是否与重要性数组匹配
            if len(feature_names_processed) != len(importance):
                 warnings.warn(f"模型 {col} 的特征数量 ({len(importance)}) 与提供的特征名数量 ({len(feature_names_processed)}) 不匹配！检查模型和传入的名称列表。")
                 # 可以选择跳过或尝试继续，但结果可能不准确
                 continue # 跳过此模型

            # --- 判断物料模型等 (逻辑不变) ---
            if hasattr(model, 'material_zero_check') and model.material_zero_check:
                feature_idx = model.feature_idx
                material = getattr(model, 'corresponding_feature_name', 'Unknown Material Feature') # 使用getattr更安全
                print(f"  主要物料: {material} (处理后特征索引: {feature_idx})")

                if 0 <= feature_idx < len(feature_names_processed): # 检查索引有效性
                     # 获取排序后的索引，不包括物料本身
                     other_importance = importance.copy()
                     other_importance[feature_idx] = -1 # 设为负数，排序时排到最后
                     sorted_idx = np.argsort(other_importance)[::-1]

                     # 显示主要物料的重要性
                     print(f"  {feature_names_processed[feature_idx]}: {importance[feature_idx]:.4f} (主要特征)")

                     # 显示其他重要特征
                     print("  其他重要特征:")
                     # --- 修正：使用 feature_names_processed ---
                     for idx in sorted_idx[:10]: # 取前10个非主要特征
                         if importance[idx] > 1e-9: # 仅显示有意义的重要性
                             print(f"    {feature_names_processed[idx]}: {importance[idx]:.4f}")
                else:
                     print(f"  警告: 物料特征索引 {feature_idx} 无效，无法显示主要特征重要性。")

            else: # 标准模型
                # 获取排序后的索引
                sorted_idx = np.argsort(importance)[::-1]
                print("  Top 10 重要特征:")
                # --- 修正：使用 feature_names_processed ---
                for idx in sorted_idx[:10]:
                    if importance[idx] > 1e-9: # 仅显示有意义的重要性
                         print(f"    {feature_names_processed[idx]}: {importance[idx]:.4f}") # 使用正确的列表

    except Exception as e:
        print(f"分析特征重要性时发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
# ======================
# 模型保存函数 - 优化特征映射保存
# ======================
def save_models(emission_models, total_model_ensemble, preprocessor, feature_names, 
               emission_cols, feature_categories):
    """
    保存训练好的模型和相关信息，包括特征映射
    """
    
    try:
        # 创建特征名称与索引的映射
        feature_mapping = {name: i for i, name in enumerate(feature_names)}
        
        # 保存物料映射和特征分类
        joblib.dump(feature_categories, 'feature_categories.pkl')
        
        # 保存特征映射
        joblib.dump(feature_mapping, 'feature_mapping.pkl')
        
        # 保存常规信息
        joblib.dump(preprocessor, 'preprocessor.pkl')
        joblib.dump(feature_names, 'feature_names.pkl')
        joblib.dump(emission_cols, 'emission_cols.pkl')
        
        # 保存总模型
        joblib.dump(total_model_ensemble, 'total_model_ensemble.pkl')
        
        # 确保每个排放模型都有正确的特征名称属性
        for col, model in emission_models.items():
            # 添加或更新特征映射
            model.feature_mapping = feature_mapping.copy()
            model.feature_names = feature_names.copy()
            
            safe_col = col.replace('/', '_')
            joblib.dump(model, f'{safe_col}_model.pkl')
        
        print("所有模型和相关信息已保存")
        print(f"保存的特征映射包含 {len(feature_mapping)} 个特征")
        
    except Exception as e:
        print(f"保存模型时发生错误: {str(e)}")
        import traceback
        traceback.print_exc()


# ======================
# 模型加载函数 - 增强错误处理
# ======================
def load_models():
    """
    加载保存的模型和预处理器
    """
    try:
        # 加载基本信息
        feature_categories = joblib.load('feature_categories.pkl')
        preprocessor = joblib.load('preprocessor.pkl')
        feature_names = joblib.load('feature_names.pkl')
        emission_cols = joblib.load('emission_cols.pkl')
        
        # 加载特征映射
        try:
            feature_mapping = joblib.load('feature_mapping.pkl')
            print(f"已加载特征映射，包含 {len(feature_mapping)} 个特征")
            
            # 将特征映射添加到预处理器
            preprocessor.feature_name_to_index_ = feature_mapping
        except (FileNotFoundError, AttributeError) as e:
            print(f"无法加载特征映射，将重新创建: {str(e)}")
            feature_mapping = {name: i for i, name in enumerate(feature_names)}
            
            # 保存新创建的映射以便后续使用
            try:
                joblib.dump(feature_mapping, 'feature_mapping.pkl')
                print("已创建并保存新的特征映射")
            except Exception as save_err:
                print(f"保存新特征映射时出错: {str(save_err)}")
        
        # 加载总模型
        total_model_ensemble = joblib.load('total_model_ensemble.pkl')
        
        # 添加特征映射到总模型
        total_model_ensemble.feature_mapping = feature_mapping
        total_model_ensemble.feature_names = feature_names
        
        # 加载各分项排放模型
        emission_models = {}
        for col in emission_cols:
            safe_col = col.replace('/', '_')
            try:
                model = joblib.load(f'{safe_col}_model.pkl')
                
                # 添加特征映射到每个模型
                model.feature_mapping = feature_mapping
                model.feature_names = feature_names
                
                emission_models[col] = model
            except FileNotFoundError:
                print(f"无法加载模型文件: {safe_col}_model.pkl")
            except Exception as model_err:
                print(f"加载模型 {col} 时发生错误: {str(model_err)}")
        
        if not emission_models:
            raise Exception("未能加载任何排放模型，请检查模型文件是否存在")
        
        return emission_models, total_model_ensemble, preprocessor, feature_names, emission_cols, feature_categories
    
    except FileNotFoundError as e:
        print(f"找不到必要的模型文件: {str(e)}")
        print("请先训练模型并保存，然后再尝试加载")
        raise
    except Exception as e:
        print(f"加载模型时发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
        raise

# ======================
# 一致性检查函数
# ======================
# 一致性检查函数 - 【修改】移除 total_model_ensemble 参数，调整内部逻辑
# ======================
def check_emission_consistency(input_data, emission_models, #【移除】 total_model_ensemble,
                              preprocessor, feature_names, emission_cols, feature_categories):
    """
    检查分部碳排放之和与（基于分项和的）总碳排放预测的一致性。
    【修改】不再需要 total_model_ensemble 参数。
    """
    try:
        # 获取预测结果 (调用已修改、不需 total_model_ensemble 的预测函数)
        prediction = predict_with_improved_constraints(
            input_data, emission_models, #【移除】
            preprocessor, emission_cols, feature_categories
        )

        # 检查是否有错误
        if "error" in prediction:
            print(f"预测过程中发生错误: {prediction['error']}")
            return prediction

        # 计算分部排放之和 (基于预测结果的 breakdown)
        sum_of_components = sum(prediction['emission_breakdown'].values())

        # 获取基于分项和的总排放 (来自预测函数的结果)
        sum_based_prediction = prediction['total_emission'] # 这个已经是最终的分项和结果了

        # 【修改】计算差异现在是比较预测函数返回的总和 与 手动加和breakdown 的差异
        # 理论上这两个值应该非常接近 (可能因浮点数精度略有差异)
        absolute_difference = sum_based_prediction - sum_of_components
        relative_difference = (absolute_difference / sum_based_prediction * 100) if sum_based_prediction > 1e-9 else 0 # 避免除零

        # 返回结果
        result = {
            'sum_based_prediction': sum_based_prediction, # 使用更清晰的键名
            'sum_of_components_recalculated': sum_of_components, # 明确是重新计算的
            'absolute_difference': absolute_difference,
            'relative_difference': relative_difference,
            'emission_breakdown': prediction['emission_breakdown']
        }

        # 打印结果 【修改】调整打印信息
        print("\n===== 碳排放预测一致性检查 (基于分项和) =====")
        print(f"模型预测总排放量 (分项和): {sum_based_prediction:.4f} kgCO₂e")
        print(f"分部排放之和 (重新计算): {sum_of_components:.4f} kgCO₂e")
        print(f"绝对差异 (应接近0): {absolute_difference:.4f} kgCO₂e")
        # print(f"相对差异: {relative_difference:.4f}%") # 相对差异意义不大，因为两者应相等

        if abs(absolute_difference) > 1e-6: # 使用一个小的阈值来检查浮点数误差
            warnings.warn(f"注意: 预测总排放与分项重新加和存在微小差异 ({absolute_difference:.2e})，可能由浮点精度导致。")
        else:
            print("预测总排放与分项加和一致。")

        # 输出各分部排放 (不变)
        print("\n各分部排放明细:")
        for col, value in sorted(prediction['emission_breakdown'].items(), key=lambda x: x[1], reverse=True):
            print(f"  {col}: {value:.4f} kgCO₂e")

        return result

    except Exception as e:
        print(f"一致性检查过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return {
            'sum_based_prediction': None,
            'sum_of_components_recalculated': None,
            'absolute_difference': None,
            'relative_difference': None,
            'emission_breakdown': {},
            'error': str(e)
        }
# ======================
def plot_learning_curves(evals_result, model_name):
    """绘制学习曲线"""
    plt.figure(figsize=(10, 6))
    train_metric = evals_result['training']['rmse']
    valid_metric = evals_result['valid']['rmse']
    plt.plot(train_metric, label='Training RMSE')
    plt.plot(valid_metric, label='Validation RMSE')
    plt.xlabel('Iterations')
    plt.ylabel('RMSE')
    plt.title(f'{model_name} Learning Curve')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'{model_name}_learning_curve.png')
    plt.show() 
    plt.close()

def plot_feature_importance(feature_names, importance, top_n=20):
    """绘制特征重要性图"""
    importance_df = pd.DataFrame({'feature': feature_names, 'importance': importance})
    importance_df = importance_df.sort_values('importance', ascending=False).head(top_n)
    
    plt.figure(figsize=(10, 8))
    sns.barplot(x='importance', y='feature', data=importance_df)
    plt.title('Feature Importance')
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    plt.close()

def plot_actual_vs_predicted(y_true, y_pred, title):
    """
    绘制实际值与预测值的散点图，并随机打乱点以获得更好的视觉效果。

    Args:
        y_true: 实际目标值 (类似数组的结构，如 list, numpy array, pandas Series)。
        y_pred: 模型预测的目标值 (类似数组的结构)。
        title: 图表标题的后缀。
    """
    # 确保输入是 NumPy 数组，以便进行索引和计算
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # --- 核心改动：打乱数据点顺序 ---
    indices = np.arange(len(y_true))
    np.random.shuffle(indices) # 原地打乱索引

    y_true_shuffled = y_true[indices]
    y_pred_shuffled = y_pred[indices]
    # --- 打乱结束 ---

    plt.figure(figsize=(8, 8))

    # 使用打乱后的数据绘图
    plt.scatter(y_true_shuffled, y_pred_shuffled, alpha=0.6, s=25, label='Data Points') # s 控制点的大小

    # 动态确定绘图范围，使 y=x 线更贴合数据
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    margin = (max_val - min_val) * 0.05 # 留出 5% 的边距
    plot_lim = [min_val - margin, max_val + margin]

    # 绘制理想情况下的 y=x 对角线
    plt.plot(plot_lim, plot_lim, 'r--', linewidth=1.5, label='Ideal (y=x)') # 使用红色虚线

    # 设置坐标轴范围
    plt.xlim(plot_lim)
    plt.ylim(plot_lim)

    # 添加标签和标题
    plt.xlabel('Actual Values (kgCO₂e)', fontsize=12)
    plt.ylabel('Predicted Values (kgCO₂e)', fontsize=12)
    plt.title(f'Actual vs. Predicted - {title}', fontsize=14)

    # 添加网格线和图例
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(fontsize=10)

    # 确保 x 和 y 轴的刻度比例相同，使对角线为 45 度
    plt.gca().set_aspect('equal', adjustable='box')

    # 保存图像
    save_path = f'actual_vs_predicted_{title}_shuffled.png' # 文件名加后缀区分
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"已将打乱顺序后的实际值vs预测值图保存至: {save_path}")

    # 显示图像 (根据需要取消注释或修改 block 参数)
    #plt.show() # 非阻塞显示
    plt.show(block=True) # 阻塞显示，直到关闭窗口

    # 关闭图形，释放内存
    plt.close()
def plot_actual_and_predicted_vs_index(y_true, y_pred, title_suffix, max_points=1000):
    """
    在同一图上绘制实际值（蓝色散点）和预测值（红色散点）与样本索引的关系。
    为了性能和可读性，如果样本过多，会随机抽取一部分进行绘制。

    Args:
        y_true: 实际目标值 (类似数组的结构)。
        y_pred: 模型预测的目标值 (类似数组的结构)。
        title_suffix: 图表标题的后缀 (例如 'Total_Emissions_Ensemble')。
        max_points: 图上最多绘制的点数，防止数据过多导致卡顿和视觉混乱。
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n_samples = len(y_true)

    # --- 如果样本过多，进行随机抽样 ---
    if n_samples > max_points:
        print(f"数据点 ({n_samples}) 超过最大限制 ({max_points})，将随机抽取 {max_points} 个点进行绘图。")
        indices = np.random.choice(n_samples, max_points, replace=False)
        indices.sort() # 保持索引的递增顺序，使图形更自然
    else:
        indices = np.arange(n_samples)

    y_true_sampled = y_true[indices]
    y_pred_sampled = y_pred[indices]
    plot_indices = indices # 使用抽样后的索引作为横坐标，或者也可以用 np.arange(len(indices))

    plt.figure(figsize=(12, 6)) # 可以适当调整图形大小

    # 绘制实际值散点 (蓝色)
    plt.scatter(plot_indices, y_true_sampled, color='blue', label='Actual Values', alpha=0.7, s=15)

    # 绘制预测值散点 (红色)
    plt.scatter(plot_indices, y_pred_sampled, color='red', label='Predicted Values', alpha=0.7, s=15)

    # 添加图例、标题和标签
    plt.legend(loc='best')
    plt.title(f'Actual vs. Predicted Values Comparison - {title_suffix}', fontsize=14)
    plt.xlabel('Sample Index (Randomly Sampled if > max_points)', fontsize=12)
    plt.ylabel('Value (kgCO₂e)', fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()

    # 保存图像
    save_path = f'actual_predicted_vs_index_{title_suffix}.png'
    plt.savefig(save_path, dpi=300)
    print(f"已将实际值与预测值对比图（按索引）保存至: {save_path}")

    # 显示图像 (可选)
    # plt.show()

    # 关闭图形
    plt.close()
def plot_test_scenario_analysis(test_df, emission_models, 
                              preprocessor, feature_names, emission_cols, feature_categories):
    """
    基于测试集的真实场景数据，使用【分项预测值之和】进行预测并生成箱线图。
    """
    try:
        # --- 预处理测试数据 (与之前相同) ---
        test_df_with_totals = add_raw_energy_totals(test_df, feature_categories)
        # 确保使用预处理器训练时的列顺序和存在性 (与 plot_simplified_stacked_emission_breakdown 类似)
        expected_cols = preprocessor.feature_names_
        missing_cols = [col for col in expected_cols if col not in test_df_with_totals.columns]
        if missing_cols:
            warnings.warn(f"    测试数据缺少预处理器期望的列: {missing_cols}。将尝试使用存在的列填充NaN。")
            for col in missing_cols:
                 test_df_with_totals[col] = np.nan # 填充NaN以便插补器处理

        try:
            # 使用预期顺序选择列进行转换
            X_test_processed = preprocessor.transform(test_df_with_totals[expected_cols])
        except Exception as e:
            print(f"    错误：预处理测试数据时发生错误: {e}")
            return {'status': 'error', 'error': f'Preprocessing error: {e}'}


        # 添加能源总量特征
        X_test = X_test_processed # <--- 直接使用处理后的数据

    # --- 预测分项排放 ---
        emission_preds_list = []
        for col in emission_cols:
            if col not in emission_models:
                warnings.warn(f"Scenario Plot: Model for '{col}' not found, predicting zeros.")
                emission_preds_list.append(np.zeros((X_test.shape[0], 1))) # 使用 X_test 的行数
                continue
            model = emission_models[col]
            try:
                pred = model.predict(X_test) # <--- 使用正确的 X_test (即 X_test_processed)
                # ... (约束应用代码, 注意 f_idx 对应 X_test 的列) ...
                if getattr(model, 'material_zero_check', False) and getattr(model, 'feature_idx', -1) != -1:
                    f_idx = model.feature_idx
                    if 0 <= f_idx < X_test.shape[1]: # 检查 X_test 的维度
                        zero_mask = np.abs(X_test[:, f_idx]) < 1e-6
                        pred[zero_mask] = 0.0
                    else:
                        warnings.warn(f"Scenario Plot {col}: Invalid feature_idx {f_idx} for data shape {X_test.shape}. Skipping zero check.")

                pred = np.maximum(pred, 0) # 确保非负
                emission_preds_list.append(pred.reshape(-1, 1))
            except Exception as e_pred:
                warnings.warn(f"Scenario Plot: Error predicting '{col}': {e_pred}. Predicting zeros.")
                emission_preds_list.append(np.zeros((X_test.shape[0], 1)))

        emission_preds_np = np.hstack(emission_preds_list) # (n_samples, n_emission_models)

        # --- 计算分项和 (这是我们要绘制的值) ---
        components_sum = np.sum(emission_preds_np, axis=1) # 结果是 1D array

        # --- (不再需要集成模型预测步骤) ---
        # X_ensemble_test = np.hstack([X_test, emission_preds_np, components_sum.reshape(-1, 1)])
        # total_preds = total_model_ensemble.predict(X_ensemble_test)

        # --- 构建结果DataFrame (关键修改处) ---
        results = test_df[['Battery_Type', 'Component_Country', 'Assembly_Country']].copy()
        # 将 'Predicted_Emission' 列的值设置为分项和
        results['Predicted_Emission'] = components_sum # 直接赋 1D array

        # --- 过滤有效场景组合 (与之前相同) ---
        scenario_counts = results.groupby(['Battery_Type', 'Component_Country', 'Assembly_Country']).size()
        valid_scenarios = scenario_counts[scenario_counts >= 5].index.tolist()
        plot_data = results[
            results.set_index(['Battery_Type', 'Component_Country', 'Assembly_Country']).index.isin(valid_scenarios)
        ]

        if plot_data.empty:
             print("    警告：过滤后没有有效的场景数据可供绘图。")
             return {'status': 'error', 'error': 'No valid scenarios left after filtering'}


        # --- 绘图 (修改标题、标签和保存名) ---
        n_scenarios = len(valid_scenarios)
        plt.figure(figsize=(max(12, n_scenarios*1.5), 8))
        plot_data['Composite_Group'] = plot_data['Assembly_Country'] + '\n' + plot_data['Component_Country']

        with plt.style.context(['science', 'ieee', 'no-latex']):
            sns.boxplot(
                x='Composite_Group',
                y='Predicted_Emission', # Y轴现在代表分项和
                hue='Battery_Type',
                data=plot_data,
                palette='muted',
                linewidth=1.5,
                showfliers=False,
                width=0.7,
                notch=True
            )

            # 高级美化 (修改标题和Y轴标签)
            plt.title('Test Set Emission Distribution by Scenario (Sum of Components)\n' #<--- 修改标题
                     f"(Total {len(valid_scenarios)} Valid Scenarios)",
                     fontsize=14, pad=20)
            plt.xlabel('Assembly Country \\ Component Country',
                      fontsize=12, labelpad=15)
            plt.ylabel('Sum of Predicted Component Emissions (kgCO₂e)', #<--- 修改Y轴标签
                      fontsize=12, labelpad=10)
            plt.xticks(rotation=45, ha='right', fontsize=10)
            plt.yticks(fontsize=10)
            plt.grid(axis='y', linestyle='--', alpha=0.7)

            # 添加统计标注 (逻辑不变，但标注的是分项和的中位数)
            ax = plt.gca()
            # The boxplot function calculates necessary stats internally from the provided data
            # So, the existing annotation loop should work correctly for the sum data.

            # 优化图例 (不变)
            plt.legend(title='Battery Type',
                      frameon=True,
                      shadow=True,
                      loc='upper right',
                      bbox_to_anchor=(1.15, 1))

            plt.tight_layout()
            save_path = 'test_scenario_analysis_sum.png' #<--- 修改保存文件名
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  基于分项和的场景分析图已保存至: {save_path}")
            plt.show()
            plt.close() # 关闭图形

        return {
            'status': 'success',
            'valid_scenarios': valid_scenarios,
            'plot_path': save_path #<--- 返回修改后的路径
        }

    except Exception as e:
        print(f"测试集场景分析失败 (分项和模式): {str(e)}")
        import traceback
        traceback.print_exc()
        return {
            'status': 'error',
            'error': str(e)
        }
# 主函数
def perform_material_sensitivity_analysis(
    target_material_name,    # 目标材料的特征列名 (例如 'Cathode_active_material_1')
    material_values_range,   # 用于测试该材料的 NumPy 值数组
    base_scenario_input,     # 包含 *所有其他* 输入固定值的字典
    emission_models,         # 训练好的各分项排放模型
    preprocessor,            # 拟合好的预处理器
    emission_cols,           # 排放列名列表
    feature_categories       # 特征分类字典
):
    """
    对单一材料输入执行敏感性分析。

    Args:
        target_material_name (str): 需要改变其值的材料特征的精确列名。
        material_values_range (np.array): 目标材料的输入值数组。
        base_scenario_input (dict): 一个包含预处理器所需的所有其他输入特征值的字典。
                                     该字典初始时不应包含 target_material_name 键。
        emission_models (dict): 训练好的分项模型。
        preprocessor: 拟合好的预处理器对象。
        emission_cols (list): 排放列名。
        feature_categories (dict): 特征分类。

    Returns:
        dict: 包含 'material_values' 和 'predicted_emissions' 的字典，或者包含 'error'。
              如果预测持续失败，则返回 {'error': ...}。
    """
    print(f"\n--- 开始对材料进行敏感性分析: {target_material_name} ---")
    print(f"  将在 {len(material_values_range)} 个值上改变 '{target_material_name}'。")
    print(f"  基准情景包含的键 ({len(base_scenario_input)}): {list(base_scenario_input.keys())[:5]}...") # 打印前几个键名

    # 检查目标材料是否意外地出现在基准情景中
    if target_material_name in base_scenario_input:
        warnings.warn(f"在 base_scenario_input 中发现了 '{target_material_name}'。该值将被覆盖。")
        # 不需要移除，因为后面会被覆盖

    predicted_emissions = []
    prediction_errors = 0

    # 使用 tqdm 显示进度条
    for material_value in tqdm(material_values_range, desc=f"分析 {target_material_name}"):
        # 为当前迭代创建一个可变的副本
        current_input = base_scenario_input.copy()
        # 为本次迭代设置目标材料的值
        current_input[target_material_name] = material_value

        # 使用现有的约束预测函数进行预测
        try:
            # 注意：这里调用的是你之前修改过的，基于分项和的预测函数
            prediction_result = predict_with_improved_constraints(
                current_input,          # 包含变化后材料值的字典
                emission_models,
                preprocessor,
                emission_cols,
                feature_categories
            )

            # 检查预测是否成功
            if "error" in prediction_result or prediction_result.get('total_emission') is None:
                print(f"  警告: 当 {target_material_name} = {material_value:.4f} 时预测失败。错误: {prediction_result.get('error', '返回了 None')}")
                predicted_emissions.append(np.nan) # 对失败的预测使用 NaN
                prediction_errors += 1
            else:
                predicted_emissions.append(prediction_result['total_emission'])

        except Exception as e:
            print(f"  当 {target_material_name} = {material_value:.4f} 时预测过程中出错: {e}")
            traceback.print_exc()
            predicted_emissions.append(np.nan)
            prediction_errors += 1

    print(f"--- {target_material_name} 的敏感性分析完成 ---")
    if prediction_errors > 0:
        print(f"  注意: 分析过程中遇到了 {prediction_errors} 次预测错误。")
        if prediction_errors == len(material_values_range):
             print("  错误: 所有预测均失败，无法继续。")
             return {'error': f'{target_material_name} 的所有预测都失败了'}

    # 返回结果
    return {
        'material_values': material_values_range,
        'predicted_emissions': np.array(predicted_emissions) # 转换为 numpy 数组
    }

def plot_sensitivity_results(sensitivity_data, target_material_name, style='science'):
    """绘制 perform_material_sensitivity_analysis 函数的结果。"""
    if 'error' in sensitivity_data:
        print(f"无法绘制 {target_material_name} 的敏感性图: {sensitivity_data['error']}")
        return None

    material_values = sensitivity_data['material_values']
    predicted_emissions = sensitivity_data['predicted_emissions']

    # 过滤掉 NaN 值以便连续绘图，或者绘制带有间断的图
    valid_mask = ~np.isnan(predicted_emissions)
    if not np.any(valid_mask):
        print(f"没有有效的预测数据可供绘制 {target_material_name}。")
        return None

    try:
        # 如果 scienceplots 可用，则使用其样式
        # 使用 contextlib.nullcontext() 作为备选，避免在没有 scienceplots 时出错
        style_context = plt.style.context(['science', 'notebook', 'no-latex']) if style == 'science' else contextlib.nullcontext()
        with style_context:
            plt.figure(figsize=(8, 6))
            # 只绘制有效点，以避免默认情况下错误地连接间断点
            plt.plot(material_values[valid_mask], predicted_emissions[valid_mask],
                     marker='o', linestyle='-', markersize=4, label='预测的总排放量')

            # 使用中文标签
            plt.xlabel(f"{target_material_name} 的输入量 (kg 或单位)", fontsize=12)
            plt.ylabel("预测的总碳排放量 (kgCO₂e)", fontsize=12)
            plt.title(f"敏感性分析: {target_material_name} 的影响", fontsize=14)
            plt.grid(True, linestyle='--', alpha=0.6)
            plt.legend(fontsize=10)
            plt.tight_layout()

            # 清理文件名（移除特殊字符）
            safe_material_name = "".join(c if c.isalnum() else "_" for c in target_material_name)
            save_path = f'sensitivity_analysis_{safe_material_name}.png'
            plt.savefig(save_path, dpi=300)
            print(f"敏感性分析图已保存至: {save_path}")
            plt.show() # 显示图形
            plt.close() # 关闭图形窗口
            return save_path

    except ImportError:
        print("警告: 未找到 'scienceplots' 库。将使用默认的 matplotlib 样式。")
        # 如果需要，可以在这里添加不使用 scienceplots 的备用绘图代码（代码类似）
        plt.figure(figsize=(8, 6))
        plt.plot(material_values[valid_mask], predicted_emissions[valid_mask],
                 marker='o', linestyle='-', markersize=4, label='预测的总排放量')
        plt.xlabel(f"{target_material_name} 的输入量 (kg 或单位)", fontsize=12)
        plt.ylabel("预测的总碳排放量 (kgCO₂e)", fontsize=12)
        plt.title(f"敏感性分析: {target_material_name} 的影响", fontsize=14)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend(fontsize=10)
        plt.tight_layout()
        safe_material_name = "".join(c if c.isalnum() else "_" for c in target_material_name)
        save_path = f'sensitivity_analysis_{safe_material_name}_default_style.png'
        plt.savefig(save_path, dpi=300)
        print(f"敏感性分析图已保存至: {save_path}")
        plt.show()
        plt.close()
        return save_path
    except Exception as plot_err:
        print(f"绘制敏感性结果图时出错: {plot_err}")
        plt.close() # 确保即使出错也关闭图形
        return None
# ======================
def main():
    cv_results_package = None
    try:
        # 数据加载
        data_path = '工作簿2.xlsx'
        try:
            df = pd.read_excel(data_path)
            print(f"成功加载数据，共 {df.shape[0]} 行，{df.shape[1]} 列")
        except FileNotFoundError:
            print(f"错误: 找不到数据文件 '{data_path}'")
            return
        except Exception as e:
            print(f"加载数据时发生错误: {str(e)}")
            return
        
        # 特征分类
        feature_categories = categorize_features(df)
        
        # 定义目标和特征列
        target_col = feature_categories['total_emission_col']
        emission_cols = (
            feature_categories['material_emission_cols'] + 
            feature_categories['electricity_emission_cols'] + 
            feature_categories['heat_emission_cols'] + 
            feature_categories['misc_emission_cols']
        )
        cat_cols = ['Battery_Type', 'Component_Country', 'Assembly_Country']
        cat_cols = [col for col in cat_cols if col in df.columns]  # 过滤不存在的列
        
        # 确保energy_total_cols不在num_cols中
        num_cols = [c for c in df.columns if c not in cat_cols + emission_cols + [target_col]]
        print(f"  识别出的数值特征 (num_cols): {num_cols}") # 打印检查是否包含电力/热力分项
        
        # 打印数据概览
        print("数据概览:")
        print(f"  样本数量: {df.shape[0]}")
        print(f"  特征数量: {len(cat_cols) + len(num_cols)}")
        print(f"  分项排放指标: {len(emission_cols)}")
        
        # 训练/测试集划分
        train_df, temp_df = train_test_split(df, test_size=0.4, random_state=42)
        val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)
        print(f"训练集样本: {train_df.shape[0]}, 测试集样本: {test_df.shape[0]}")
    
        # 生成约束样本
        print("\n生成满足物理约束的合成样本...")
        synthetic_df = generate_constraint_samples(train_df, feature_categories)
        print(f"  生成了 {len(synthetic_df)} 个合成样本")
        
        # 合并原始数据和约束样本
        train_df_augmented = pd.concat([train_df, synthetic_df], ignore_index=True)
        print(f"  增强后的训练集大小: {train_df_augmented.shape[0]} 行")
        
        print("\n预处理训练数据 (不含 Raw Totals)...")
        # 【修改】接收变量名改变，不再有 _with_energy, _extended
        X_train, y_emissions_train, y_total_train, preprocessor, feature_names_processed = preprocess_data(
            train_df_augmented, target_col, emission_cols, cat_cols, num_cols, feature_categories
        )
        # 【修改】获取处理后特征的映射
        feature_mapping_processed = preprocessor.feature_mapping_
        print(f"  处理后训练特征形状: {X_train.shape}")
        print(f"  处理后特征名数量: {len(feature_names_processed)}")

        # 【移除】不再需要 X_orig 保留 num_cols，因为 num_cols 包含了所有需要的数值输入
        # X_orig = train_df[num_cols]

        # 预处理测试数据
        print("\n预处理测试数据 (不含 Raw Totals)...")
        # 确保测试集包含预处理器期望的原始列
        expected_original_cols = preprocessor.feature_names_
        missing_orig_cols_test = [col for col in expected_original_cols if col not in test_df.columns]
        if missing_orig_cols_test:
            warnings.warn(f"Test data missing columns expected by preprocessor: {missing_orig_cols_test}. Filling with NaN.")
            for col in missing_orig_cols_test:
                test_df[col] = np.nan # 添加缺失列
        # 【修改】直接使用 preprocessor.transform
        X_test = preprocessor.transform(test_df[expected_original_cols]) # 使用原始列顺序输入
        y_emissions_test = test_df[emission_cols]
        y_total_test = test_df[target_col]
        print(f"  处理后测试特征形状: {X_test.shape}")


        # 训练改进的模型 【修改】传递处理后的变量
        print("\n训练改进的物理约束模型 (基于处理后特征)...")
        emission_models, total_model_ensemble = train_improved_models(
                    X_train,                     # 【修改】处理后的 X 特征
                    y_emissions_train,           # (不变) 对应的 y 分项排放
                    y_total_train,               # (不变) 对应的 y 总排放
                    emission_cols,               # (不变)
                    feature_categories,          # (不变)
                    feature_names_processed,     # 【修改】处理后的特征名列表
                    feature_mapping_processed,   # 【修改】处理后特征的映射
                    preprocessor,                # (不变) 拟合的预处理器
                    train_df.drop(columns=emission_cols + [target_col], errors='ignore'), # (不变) 原始训练特征DF (用于约束)
                    train_df[emission_cols]      # (不变) 原始训练排放DF (用于约束)
                    #【移除】 X_orig 不再需要
                )
        print("\n预处理验证数据 (不含 Raw Totals)...")
        missing_orig_cols_val = [col for col in expected_original_cols if col not in val_df.columns]
        if missing_orig_cols_val:
             warnings.warn(f"Validation data missing columns expected by preprocessor: {missing_orig_cols_val}. Filling with NaN.")
             for col in missing_orig_cols_val:
                 val_df[col] = np.nan
        # 【修改】直接使用 preprocessor.transform
        X_val = preprocessor.transform(val_df[expected_original_cols])
        y_emissions_val = val_df[emission_cols]
        y_total_val = val_df[target_col]
        print(f"  处理后验证特征形状: {X_val.shape}")
        # 在验证集上评估并生成可视化
        '''print("\n=== 验证集评估与可视化 ===")
        val_metrics = evaluate_models(
            X_val_with_energy, 
            y_emissions_val, 
            y_total_val,
            emission_models, 
            total_model_ensemble,
            emission_cols,
            feature_categories,
            preprocessor.feature_names_extended_  # 确保传递正确的特征名
        )'''
        print("\n进行测试集多场景分析 (基于分项和)...")
        # 【注意】plot_test_scenario_analysis 也需要使用处理后的 feature_names_processed
        #        并且其内部实现已修改为使用分项和
        scenario_analysis_result = plot_test_scenario_analysis(
            test_df,
            emission_models,
           
            preprocessor,
            feature_names_processed, # 【修改】
            emission_cols,
            feature_categories
        )
        
        if scenario_analysis_result['status'] == 'success':
            print(f"生成场景分析图: {scenario_analysis_result['plot_path']}")
            print(f"有效场景数量: {len(scenario_analysis_result['valid_scenarios'])}")
        else:
            print("场景分析失败")
        simplified_plot_result = plot_simplified_stacked_emission_breakdown(
            test_df,
            emission_models,
            preprocessor,
            feature_names_processed, # 【修改】
            emission_cols,
            feature_categories
        )
        if simplified_plot_result['status'] == 'success':
            print(f"成功生成简化的堆叠排放分解图: {simplified_plot_result['plot_path']}")
        else:
            print(f"生成简化的堆叠排放分解图失败: {simplified_plot_result.get('error')}")
        # 保存模型
        print("\n保存模型...")
        save_models(
            emission_models, total_model_ensemble,
            preprocessor,
            feature_names_processed, # 【修改】保存处理后的特征名
            emission_cols, feature_categories
        )
        
        # 示例预测
        print("\n进行不同输入条件的预测示例:")
        
        # 1. 正常输入
        sample_input_normal = {
            'Battery_Type': 'LFP',
            'Cathode_active_material_1': 1.5,
            'Mixing_anode': 0.02,
            'Mixing_cathode': 0.164,
            'Coating_anode': 0.007,
            'Coating_cathode': 0.023,
            'Drying_anode': 5.36,
            'Drying_cathode': 30.07,
            'Calendering_anode': 0.005,
            'Calendering_cathode': 0.0123,
            'Slitting_anode': 0.01077,
            'Slitting_cathode': 0.075,
            'Stacking': 0.021,
            'Filling': 0.021,
            'Formation': 17.8,
            'Floor_heating': 0.07616,
            'Dry_room': 11,
            'Drying_anode_heat': 6.8,
            'Assembly_Country': 'Norway',
            'Component_Country': 'China'
        }
        
        # 2. 零物料输入
        sample_input_zero_material = {
            'Battery_Type': 'LFP',
            'Cathode_active_material_1': 0.0,
            'Mixing_anode': 0.02,
            'Mixing_cathode': 0.164,
            'Coating_anode': 0.007,
            'Coating_cathode': 0.023,
            'Drying_anode': 5.36,
            'Drying_cathode': 10.07,
            'Calendering_anode': 0.005,
            'Calendering_cathode': 0.0123,
            'Slitting_anode': 0.01077,
            'Slitting_cathode': 0.075,
            'Stacking': 0.021,
            'Filling': 0.021,
            'Formation': 17.8,
            'Floor_heating': 0.07616,
            'Dry_room': 11,
            'Drying_anode_heat': 6.8,
            'Assembly_Country': 'Norway'
        }
        
        # 3. 中间区域物料输入（部分特征缺失）
        sample_input_mid_material = {
            'Battery_Type': 'LFP',
            'Cathode_active_material_1': 1,
            'Drying_anode': 5.36,
            'Drying_cathode': 30.07,
            'Formation': 17.8,
            'Dry_room': 11,
            'Drying_anode_heat': 6.8,
            'Assembly_Country': 'Norway'
        }
        
        # 4. 零电力输入
        sample_input_zero_electricity = {
            'Battery_Type': 'LFP',
            'Cathode_active_material_1': 1.2,
            'Mixing_anode': 0,
            'Mixing_cathode': 0,
            'Coating_anode': 0,
            'Coating_cathode': 0,
            'Drying_anode': 0,
            'Drying_cathode': 0,
            'Calendering_anode': 0,
            'Calendering_cathode': 0,
            'Slitting_anode': 0,
            'Slitting_cathode': 0,
            'Stacking': 0,
            'Filling': 0,
            'Formation': 0,
            'Floor_heating': 0,
            'Dry_room': 0,
            'Drying_anode_heat': 6.8,
            'Assembly_Country': 'Norway'
        }
        
        # 5. 中间区域电力输入（部分特征缺失）
        sample_input_mid_electricity = {
            'Battery_Type': 'LFP',
            'Cathode_active_material_1': 1,
            'Drying_anode': 5.4,
            'Drying_cathode': 13.07,
            'Formation': 9.8,
            'Dry_room': 11,
            'Drying_anode_heat': 6.8,
            'Assembly_Country': 'China'
        }
        
        # 6. 全零输入
        sample_input_all_zero = {
            'Battery_Type': 'LFP',
            'Cathode_active_material_1': 0.0,
            'graphite': 0.0,
            'Carbon_black_Cathode': 0.0,
            'Binder_SBR_CMC_Anode': 0.0,
            'Binder_SBR_CMC_Cathode': 0.0,
            'Binder_PVDF_Anode': 0.0,
            'Binder_PVDF_Cathode': 0.0,
            'Copper_Foil': 0.0,
            'Copper_Tab': 0.0,
            'Aluminum_Foil': 0.0,
            'Aluminum_Tab': 0.0,
            'Aluminum_Container': 0.0,
            'Electrolyte_LiPF6': 0.0,
            'Electrolyte_EC': 0.0,
            'Electrolyte_DMC': 0.0,
            'Plastic_PE_Separator': 0.0,
            'Plastic_CPP_Container': 0.0,
            'Plastic_PET_Container': 0.0,
            'Nylon_Carbon_Fiber_Container': 0.0,
            'Mixing_anode': 0.0,
            'Mixing_cathode': 0.0,
            'Coating_anode': 0.0,
            'Coating_cathode': 0.0,
            'Drying_anode': 0.0,
            'Drying_cathode': 0.0,
            'Calendering_anode': 0.0,
            'Calendering_cathode': 0.0,
            'Slitting_anode': 0.0,
            'Slitting_cathode': 0.0,
            'Stacking': 0.0,
            'Filling': 0.0,
            'Formation': 0.0,
            'Floor_heating': 0.0,
            'Dry_room': 0.0,
            'Miscellaneous': 0.0,
            'Drying_anode_heat': 0.0,
            'Drying_cathode_heat': 0.0,
            'Dry_room_heat': 0.0,
            'Assembly_Country': 'China'
        }
        
        # 使用改进的约束预测函数
        print("\n预测示例 1: 正常输入")
        prediction_normal = predict_with_improved_constraints(
            sample_input_normal, emission_models, 
            preprocessor,  emission_cols, feature_categories
        ) 
        
        print("\n预测示例 2: 零物料输入")
        prediction_zero_material = predict_with_improved_constraints(
            sample_input_zero_material, emission_models, 
            preprocessor,  emission_cols, feature_categories
        )
        
        print("\n预测示例 3: 中间区域物料输入（部分特征缺失）")
        prediction_mid_material = predict_with_improved_constraints(
            sample_input_mid_material, emission_models, 
            preprocessor,  emission_cols, feature_categories
        )
        
        print("\n预测示例 4: 零电力输入")
        prediction_zero_electricity = predict_with_improved_constraints(
            sample_input_zero_electricity, emission_models,
            preprocessor,  emission_cols, feature_categories
        )
        
        print("\n预测示例 5: 中间区域电力输入（部分特征缺失）")
        prediction_mid_electricity = predict_with_improved_constraints(
            sample_input_mid_electricity, emission_models,
            preprocessor,  emission_cols, feature_categories
        )
        
        print("\n预测示例 6: 全零输入")
        prediction_all_zero = predict_with_improved_constraints(
            sample_input_all_zero, emission_models,
            preprocessor,  emission_cols, feature_categories
        )
        
        # 打印预测结果
        print("\n==== 正常输入预测结果 ====")
        if "error" in prediction_normal:
            print(f"预测出错: {prediction_normal['error']}")
        else:
            print(f"总碳排放量: {prediction_normal['total_emission']:.2f} kgCO₂e")
            print("主要分项排放:")
            for name, value in sorted([(name, value) for name, value in prediction_normal['emission_breakdown'].items()],
                                    key=lambda x: x[1], reverse=True)[:5]:
                print(f"  {name}: {value:.2f} kgCO₂e")
    
        print("\n==== 零物料输入预测结果 ====")
        if "error" in prediction_zero_material:
            print(f"预测出错: {prediction_zero_material['error']}")
        else:
            print(f"总碳排放量: {prediction_zero_material['total_emission']:.2f} kgCO₂e")
            print("物料相关排放:")
            material_emission_col = f"Cathode_active_material_1_Carbon_Emissions"
            if material_emission_col in prediction_zero_material['emission_breakdown']:
                print(f"  {material_emission_col}: {prediction_zero_material['emission_breakdown'][material_emission_col]:.2f} kgCO₂e  <-- 零物料对应零排放")
    
        print("\n==== 中间区域物料输入预测结果 ====")
        if "error" in prediction_mid_material:
            print(f"预测出错: {prediction_mid_material['error']}")
        else:
            print(f"总碳排放量: {prediction_mid_material['total_emission']:.2f} kgCO₂e")
            print("物料相关排放:")
            material_emission_col = f"Cathode_active_material_1_Carbon_Emissions"
            if material_emission_col in prediction_mid_material['emission_breakdown']:
                print(f"  {material_emission_col}: {prediction_mid_material['emission_breakdown'][material_emission_col]:.2f} kgCO₂e  <-- 中间物料值")
    
        print("\n==== 零电力输入预测结果 ====")
        if "error" in prediction_zero_electricity:
            print(f"预测出错: {prediction_zero_electricity['error']}")
        else:
            print(f"总碳排放量: {prediction_zero_electricity['total_emission']:.2f} kgCO₂e")
            print("电力相关排放:")
            for col in feature_categories['electricity_emission_cols']:
                if col in prediction_zero_electricity['emission_breakdown']:
                    print(f"  {col}: {prediction_zero_electricity['emission_breakdown'][col]:.2f} kgCO₂e  <-- 零电力对应零/低排放")
    
        print("\n==== 中间区域电力输入预测结果 ====")
        if "error" in prediction_mid_electricity:
            print(f"预测出错: {prediction_mid_electricity['error']}")
        else:
            print(f"总碳排放量: {prediction_mid_electricity['total_emission']:.2f} kgCO₂e")
            print("电力相关排放:")
            for col in feature_categories['electricity_emission_cols']:
                if col in prediction_mid_electricity['emission_breakdown']:
                    print(f"  {col}: {prediction_mid_electricity['emission_breakdown'][col]:.2f} kgCO₂e  <-- 中间电力值")
    
        print("\n==== 全零输入预测结果 ====")
        if "error" in prediction_all_zero:
            print(f"预测出错: {prediction_all_zero['error']}")
        else:
            print(f"总碳排放量: {prediction_all_zero['total_emission']:.2f} kgCO₂e")
            print("所有分项排放均接近0，符合预期。")
        
        # 对正常输入执行一致性检查
        print("\n执行一致性检查...")
        consistency_result = check_emission_consistency(
                    sample_input_normal,       # input_data
                    emission_models,           # emission_models
                    # total_model_ensemble,    # 这个参数在函数定义中可能也需要移除（如果函数内部确实不用了）
                                            # 或者如果你在 check_emission_consistency 内部仍然需要它进行对比，
                                            # 就需要把它传回去，并相应调整其他参数位置
                    preprocessor,              # preprocessor
                    feature_names_processed,   # feature_names (处理后的)
                    emission_cols,             # emission_cols
                    feature_categories         # <--- 添加这个参数
                )
       


        print("\n改进的模型训练和预测已完成！")
        # 评估测试集性能
        test_metrics = evaluate_models(
            X_test,                 # 【修改】处理后的测试特征
            y_emissions_test,
            y_total_test,
            emission_models,
            total_model_ensemble,   # 仍然传递用于对比
            emission_cols,
            feature_categories,
            feature_names_processed, # 【修改】传递处理后的特征名
            dataset_type='test'
        )
        # ====================== 执行交叉验证 (结果稍后打印) ======================
        '''print("\n执行交叉验证 (请注意：这可能需要较长时间)...")
        try: # <--- 新增 try
            cv_results_package = cross_validate_with_improved_constraints( # <--- 赋值给变量
                df,
                target_col,               # <--- 添加 target_col
                emission_cols,            # <--- 添加 emission_cols
                cat_cols,                 # <--- 添加 cat_cols
                num_cols,                 # <--- 添加 num_cols
                feature_categories,       # <--- 添加 feature_categories
                n_splits=5                # n_splits 参数保持或调整
              
            )
            if 'error' in cv_results_package:
                print("\n!!! 交叉验证过程中出现错误:", cv_results_package['error'])
            else:
                print("...交叉验证计算完成，结果将在最后展示。") # <--- 修改打印信息
        except Exception as cv_err: # <--- 新增 except
            print(f"\n!!! 执行交叉验证时发生未捕获的异常: {cv_err}")
            traceback.print_exc()
            cv_results_package = {'error': f"交叉验证执行异常: {cv_err}"} # <--- 记录错误'''
        # ====================== 交叉验证计算结束 ======================
        try:
             emission_models, total_model_ensemble, loaded_preprocessor, \
             loaded_feature_names, loaded_emission_cols, loaded_feature_categories = load_models()
             # ... (加载和验证预处理器的代码) ...
             preprocessor = loaded_preprocessor # 使用加载的
             emission_cols = loaded_emission_cols
             feature_categories = loaded_feature_categories
        except Exception as e:
             print(f"加载模型失败: {e}。")
             return

        # --- 测试集预测 (使用新的逐行预测函数，并指定部分特征) ---

        # ******************** 主要修改点在这里 ********************
        # 1. 定义你想要模拟输入的部分特征列表 (features_to_simulate)
        #    请根据你的需求修改这个列表！
        features_to_simulate = [
            # --- 分类特征 (强烈建议保留) ---
            'Battery_Type',
            'Component_Country',
            'Assembly_Country',
            # --- 你选择保留的关键物料特征 ---
            'Cathode_active_material_1',
            
            # --- 你选择保留的关键能源/热力特征 ---
            'Drying_cathode', # 阴极干燥电耗
            'Formation',      # 化成电耗
            'Drying_anode_heat', # 阳极干燥热耗
            'Drying_anode',
            'Dry_room',
            # --- 你选择保留的其他特征 ---
            
            'Electrolyte_LiPF6',
    
            # ... 在这里添加或删除你想要模拟输入的特征名称 ...
        ]
        # 如果你想测试使用该行所有可用特征（但仍然通过逐行+NaN填充的流程），
        # 则将 features_to_simulate 设置为 None:
        # features_to_simulate = None
        # ***********************************************************

        print(f"\n--- 开始使用指定的特征子集进行测试集预测 ---")
        if features_to_simulate:
            print(f"  模拟仅输入以下特征: {features_to_simulate}")
        else:
            print("  将使用测试集中每行的所有可用特征进行预测。")

        # 2. 调用新的预测函数，并将定义的列表传给 features_to_keep
        y_pred_total_test_row, y_pred_breakdown_test_row_df = predict_test_set_row_by_row(
            test_df=test_df,
            emission_models=emission_models,
            preprocessor=preprocessor,
            emission_cols=emission_cols,          # <--- 明确传递
            feature_categories=feature_categories, # <--- 明确传递
            features_to_keep=features_to_simulate
        )

        # --- 评估逐行预测结果 (保持不变) ---
        print("\n评估测试集上的逐行预测结果...")
        y_total_test_actual = test_df[target_col].values
        y_emissions_test_actual_df = test_df[emission_cols]

        valid_preds_mask = ~np.isnan(y_pred_total_test_row)
        if not np.all(valid_preds_mask):
             print(f"警告: {np.sum(~valid_preds_mask)} 行的预测失败，将在评估中忽略。")

        if np.any(valid_preds_mask):
             # 评估总排放量...
             r2_total_row = r2_score(y_total_test_actual[valid_preds_mask], y_pred_total_test_row[valid_preds_mask])
             mae_total_row = mean_absolute_error(y_total_test_actual[valid_preds_mask], y_pred_total_test_row[valid_preds_mask])
             rmse_total_row = np.sqrt(mean_squared_error(y_total_test_actual[valid_preds_mask], y_pred_total_test_row[valid_preds_mask]))
             print("\n逐行预测 - 总排放评估:")
             print(f"  有效预测样本数: {np.sum(valid_preds_mask)}")
             print(f"  R² Score: {r2_total_row:.4f}")
             print(f"  MAE: {mae_total_row:.4f}")
             print(f"  RMSE: {rmse_total_row:.4f}")
             plot_actual_vs_predicted(y_total_test_actual[valid_preds_mask], y_pred_total_test_row[valid_preds_mask], 'Total_Emissions_RowByRow_Partial') # 标题可修改
             plot_actual_and_predicted_vs_index(y_total_test_actual[valid_preds_mask], y_pred_total_test_row[valid_preds_mask], 'Total_Emissions_RowByRow_Partial_vs_Index')

             # (可选) 评估分项排放之和...
             # ...

             # (可选) 评估单个分项排放...
             # ...
        else:
             print("测试集所有行的逐行预测均失败，无法进行评估。")

        # --- 其他分析和绘图 ---
        # ... (一致性检查、场景分析等，注意场景分析绘图函数可能需要调整以适应逐行结果) ...
        print("\n注意: 场景分析和堆叠图绘制函数可能需要修改以适配逐行预测的数据结构。")

        print("\n使用部分特征进行逐行预测的流程完成！")
        # 在 main() 函数中，找到这行 "计算并聚合 SHAP 值..." 之后的所有 SHAP 相关代码，
# 直到交叉验证结果打印之前，用下面的代码块替换

        print("\n计算并聚合 SHAP 值...")
        X_test_shap = X_test  # 使用处理后的测试数据
        feature_names_shap = feature_names_processed # 这是包含 'cat__x0', 'num__Y' 等的列表

        all_component_shap_values = []
        # 使用 X_train (处理后) 作为背景数据
        background_data = None
        if X_train.shape[0] > 0:
            # 使用 KernelExplainer 或 SamplingExplainer 可能对 LOOE 更稳健，但 TreeExplainer 通常更快
            # 这里我们继续用 TreeExplainer，但提供背景数据
            print("  创建 SHAP 背景数据...")
            background_data = shap.sample(X_train, min(100, X_train.shape[0]))
            # 或者使用中位数/均值： background_data = shap.kmeans(X_train, 10) # K-Means 聚类中心
        else:
            print("警告: 训练数据为空，无法创建 SHAP 背景数据。SHAP 解释可能不准确。")
            # 可以在此处理错误或使用测试集子集（不推荐）


        if background_data is not None:
            print("  开始计算各分项 SHAP 值...")
            for col, model in tqdm(emission_models.items(), desc="Calculating SHAP"):
                try:
                    # 尝试 TreeExplainer
                    explainer = shap.TreeExplainer(model) # 对于LGBM，通常不需要背景数据给TreeExplainer
                    # explainer = shap.TreeExplainer(model, background_data, feature_perturbation="interventional") # 另一种方式
                    shap_values_component = explainer.shap_values(X_test_shap)

                    if isinstance(shap_values_component, list): # 处理可能的列表输出
                        shap_values_component = shap_values_component[0]

                    if shap_values_component.shape[1] == X_test_shap.shape[1]:
                        all_component_shap_values.append(shap_values_component)
                    else:
                        warnings.warn(f"SHAP 值形状不匹配 for {col}. 跳过。")
                except Exception as e:
                    print(f"  计算模型 {col} 的 SHAP 值时出错: {e}")

            if all_component_shap_values:
                shapes = set(comp_shap.shape for comp_shap in all_component_shap_values)
                if len(shapes) > 1 or next(iter(shapes))[1] != X_test_shap.shape[1]:
                    print("错误: 各分项 SHAP 矩阵形状不一致或与测试数据特征数不符，无法聚合！")
                else:
                    total_shap_values = np.sum(np.array(all_component_shap_values), axis=0)
                    print("SHAP 值计算和聚合完成。")

                    print("  为 SHAP 图创建清晰的特征名称 (按顺序映射分类特征)...")

                    # --- 关键：需要原始的 cat_cols 列表 ---
                    # 假设 cat_cols 在 main 函数作用域内仍然可用
                    # 如果不是，你需要从 feature_categories 或加载的文件中获取
                    original_cat_cols = cat_cols # ['Battery_Type', 'Component_Country', 'Assembly_Country']
                    num_cat_features = len(original_cat_cols)

                    # --- 定义美化映射字典 ---
                    num_mapping_dict = { # (请确保这个字典是完整且正确的)
                      'Cathode_active_material_1': 'Cathode Material', 'graphite': 'Graphite',
                      'Carbon_black_Cathode': 'Cathode Carbon Black', 'Binder_SBR_CMC_Anode': 'Anode Binder (SBR/CMC)',
                      'Binder_SBR_CMC_Cathode': 'Cathode Binder (SBR/CMC)', 'Binder_PVDF_Anode': 'Anode Binder (PVDF)',
                      'Binder_PVDF_Cathode': 'Cathode Binder (PVDF)', 'Copper_Foil': 'Copper Foil',
                      'Copper_Tab': 'Copper Tab', 'Aluminum_Foil': 'Aluminum Foil', 'Aluminum_Tab': 'Aluminum Tab',
                      'Aluminum_Container': 'Aluminum Container', 'Electrolyte_LiPF6': 'Electrolyte LiPF6',
                      'Electrolyte_EC': 'Electrolyte EC', 'Electrolyte_DMC': 'Electrolyte DMC',
                      'Plastic_PE_Separator': 'Separator (PE)', 'Plastic_CPP_Container': 'Container (CPP)',
                      'Plastic_PET_Container': 'Container (PET)', 'Nylon_Carbon_Fiber_Container': 'Container (Nylon/CF)',
                      'Mixing_anode': 'Anode Mixing Elec.', 'Mixing_cathode': 'Cathode Mixing Elec.',
                      'Coating_anode': 'Anode Coating Elec.', 'Coating_cathode': 'Cathode Coating Elec.',
                      'Drying_anode': 'Anode Drying Elec.', 'Drying_cathode': 'Cathode Drying Elec.',
                      'Calendering_anode': 'Anode Calendering Elec.', 'Calendering_cathode': 'Cathode Calendering Elec.',
                      'Slitting_anode': 'Anode Slitting Elec.', 'Slitting_cathode': 'Cathode Slitting Elec.',
                      'Stacking': 'Stacking Elec.', 'Filling': 'Filling Elec.', 'Formation': 'Formation Elec.',
                      'Floor_heating': 'Floor Heating Elec.', 'Dry_room': 'Dry Room Elec.',
                      'Miscellaneous': 'Miscellaneous Input', 'Drying_anode_heat': 'Anode Drying Heat',
                      'Drying_cathode_heat': 'Cathode Drying Heat', 'Dry_room_heat': 'Dry Room Heat',
                    }
                    cat_mapping_dict = { # 分类特征的美化名
                        'Battery_Type': 'Battery Type',
                        'Component_Country': 'Component Country',
                        'Assembly_Country': 'Assembly Country',
                    }

                    # --- 按位置生成美化名列表 ---
                    clean_feature_names_list = []
                    processed_num_feature_index = 0 # 用于追踪 num__ 特征的索引

                    for i, processed_name in enumerate(feature_names_shap): # 遍历处理后的名称
                        clean_name = processed_name # 默认值

                        # 如果当前索引小于分类特征的数量，则按顺序映射
                        if i < num_cat_features:
                            original_cat_name = original_cat_cols[i] # 获取原始分类列名
                            clean_name = cat_mapping_dict.get(original_cat_name, original_cat_name) # 查找美化名
                            print(f"    Mapping cat feature at index {i} ('{processed_name}') to '{clean_name}' (from '{original_cat_name}')")

                        # 否则，认为是数值特征，尝试解析 num__ 前缀
                        elif processed_name.startswith('num__'):
                            original_num_name = processed_name[len('num__'):]
                            clean_name = num_mapping_dict.get(original_num_name, original_num_name.replace('_', ' '))
                            processed_num_feature_index += 1
                        # 处理其他意外情况
                        else:
                            warnings.warn(f"Unexpected feature name format: '{processed_name}'. Index {i}.")

                        clean_feature_names_list.append(clean_name)

                    print(f"  已生成 {len(clean_feature_names_list)} 个清晰的特征名称。")
                    if processed_num_feature_index != len(num_cols):
                         warnings.warn(f"Warning: Number of processed num features ({processed_num_feature_index}) doesn't match original num_cols count ({len(num_cols)}). Mapping might be shifted.")


                    # --- 能源聚合代码块 (使用修正后的 clean_feature_names_list) ---
                    print("  聚合能源相关的 SHAP 值...")
                    energy_feature_indices = []
                    energy_feature_names_orig = feature_categories['electricity_cols'] + feature_categories['heat_cols']

                    # 查找能源特征在 *处理后* 列表中的索引 (仍然基于原始名称解析)
                    for i, processed_name in enumerate(feature_names_shap):
                        # 确保只查找数值特征中的能源项
                        if processed_name.startswith('num__'):
                             original_name = processed_name[len('num__'):]
                             if original_name in energy_feature_names_orig:
                                 energy_feature_indices.append(i)

                    # 准备绘图变量 (默认不聚合)
                    shap_values_for_plot = total_shap_values
                    feature_names_for_plot_agg = clean_feature_names_list[:]
                    X_test_for_plot_data = X_test_shap

                    if not energy_feature_indices:
                        warnings.warn("SHAP 分析: 未找到能源相关特征，无法聚合。")
                    else:
                        print(f"    找到 {len(energy_feature_indices)} 个能源特征进行聚合。Indices: {energy_feature_indices}")
                        try:
                             aggregated_energy_shap = total_shap_values[:, energy_feature_indices].sum(axis=1)
                             non_energy_indices = [i for i in range(total_shap_values.shape[1]) if i not in energy_feature_indices]

                             # 更新 SHAP 值
                             shap_values_for_plot = np.hstack((
                                 total_shap_values[:, non_energy_indices],
                                 aggregated_energy_shap.reshape(-1, 1)
                             ))

                             # 更新美化后的特征名列表
                             feature_names_for_plot_agg = [clean_feature_names_list[i] for i in non_energy_indices] + ['Energy']

                             # 更新用于绘图的 X 数据 (非能源特征值 + 聚合能源 SHAP 值)
                             X_test_non_energy = X_test_shap[:, non_energy_indices]
                             X_test_for_plot_data = np.hstack((X_test_non_energy, aggregated_energy_shap.reshape(-1, 1)))

                             print(f"    聚合后 SHAP 形状: {shap_values_for_plot.shape}")
                             print(f"    聚合后特征名数量: {len(feature_names_for_plot_agg)}")
                        except IndexError as e_agg:
                             print(f"    聚合能源特征时发生索引错误: {e_agg}. 请检查 energy_feature_indices 是否有效。将不聚合。")
                             # Fallback to non-aggregated plotting variables
                             shap_values_for_plot = total_shap_values
                             feature_names_for_plot_agg = clean_feature_names_list[:]
                             X_test_for_plot_data = X_test_shap
                        except Exception as e_agg_other:
                             print(f"    聚合能源特征时发生未知错误: {e_agg_other}. 将不聚合。")
                             shap_values_for_plot = total_shap_values
                             feature_names_for_plot_agg = clean_feature_names_list[:]
                             X_test_for_plot_data = X_test_shap


                    # --- 创建最终用于绘图的 DataFrame ---
                    df_X_test_for_plot = pd.DataFrame(X_test_for_plot_data, columns=feature_names_for_plot_agg)


                  # --- 绘图代码 ---
                    print("  绘制 SHAP 摘要图...")

                  # --- 计算全局特征重要性 (用于排序) ---
                  # SHAP 默认按 mean(|SHAP value|) 排序
                    feature_importance_values = np.abs(shap_values_for_plot).mean(axis=0)
                  # 获取重要性排序后的索引 (从最重要到最不重要)
                    sorted_feature_indices = np.argsort(feature_importance_values)[::-1]

                  # --- 筛选 Top 10 特征 ---
                    top_n = 10
                    top_indices = sorted_feature_indices[:top_n]

                  # 筛选对应的 SHAP 值、特征值 (DataFrame) 和特征名
                    shap_values_top10 = shap_values_for_plot[:, top_indices]
                    df_X_test_top10 = df_X_test_for_plot.iloc[:, top_indices] # 使用 iloc 选择列
                  # feature_names_top10 = [feature_names_for_plot_agg[i] for i in top_indices] # DataFrame自带列名，这个可以不用显式传

                    print(f"  已筛选出 Top {top_n} 特征用于绘图。")

                  # 绘制 SHAP 摘要图 (Bar) - Top 10 (保持不变)
                    try:
                        plt.figure()
                      # 注意：Bar plot 使用未筛选的 shap 值和特征名，但用 max_display 控制显示
                        shap.summary_plot(
                            shap_values_for_plot,
                            features=X_test_for_plot_data,
                            feature_names=feature_names_for_plot_agg,
                            plot_type="bar",
                            max_display=top_n, # 使用 top_n
                            show=False
                        )
                        plt.title(f'Top {top_n} Global Feature Importance (SHAP)')
                        ax = plt.gca() # 获取当前坐标轴对象
                        # 在下面这行设置你想要的新标签文本，替换掉原来的英文
                        new_xlabel_text = "Mean absolute SHAP value" # <--- 修改这里！
                        # 或者更简洁的： new_xlabel_text = "平均 |SHAP 值|"
                        # 或者中文：      new_xlabel_text = "特征平均影响幅度 (平均 |SHAP 值|)"
                        ax.set_xlabel(new_xlabel_text) # 应用新的标签
                        plt.tight_layout()
                        plt.savefig(f'shap_summary_bar_top{top_n}_energy_agg.png', dpi=300, bbox_inches='tight') # 更新文件名
                        plt.close()
                        print(f"  SHAP Top {top_n} Global Importance Bar plot saved.")
                    except Exception as e_bar:
                        print(f"绘制 SHAP Bar 图时出错: {e_bar}")
                        plt.close()

                  # 绘制 SHAP 摘要图 (Dot) - Top 10 (使用筛选后的数据)
                    try:
                        plt.figure()
                      # --- 传递筛选后的数据给点状图 ---
                        shap.summary_plot(
                            shap_values_top10,      # <--- 筛选后的 SHAP 值
                            features=df_X_test_top10, # <--- 筛选后的 DataFrame (包含特征值和名称)
                            show=False
                          # 不需要 feature_names 参数，因为 DataFrame 自带列名
                        )
                        plt.title(f'Top {top_n} SHAP Summary Plot') # <--- 更新标题
                        plt.tight_layout()
                      # 确保文件名反映 Top 10
                        plt.savefig(f'shap_summary_dot_top{top_n}_energy_agg.png', dpi=300, bbox_inches='tight')
                        plt.close()
                        print(f"  SHAP Top {top_n} Global Importance Dot plot saved.")
                    except Exception as e_dot:
                        print(f"绘制 SHAP Dot 图时出错: {e_dot}")
                        plt.close()

            else: # if not all_component_shap_values:
                print("未能计算任何有效的分项 SHAP 值。")

        else: # if background_data is None:
             print("无法创建背景数据，跳过 SHAP 分析。")
                # ====================== 在所有其他输出之后，打印交叉验证结果 ======================
        print("\n\n" + "="*20 + " 交叉验证结果总结 " + "="*20)
        if cv_results_package is not None:
            if 'error' in cv_results_package:
                print("\n交叉验证过程中出现错误:", cv_results_package['error'])
            elif 'summary' in cv_results_package:
                print("\n--- 交叉验证汇总统计 (均值 ± 标准差) ---")
                cv_summary = cv_results_package['summary']
                # --- 新增：打印 cv_summary 中的具体指标 ---
                #print(f"  Ensemble Model R²:       {cv_summary.get('ensemble_r2_mean', np.nan):.4f} ± {cv_summary.get('ensemble_r2_std', np.nan):.4f}")
                print(f"  Sum of Components R²:    {cv_summary.get('sum_r2_mean', np.nan):.4f} ± {cv_summary.get('sum_r2_std', np.nan):.4f}")
                #print(f"  Ensemble Model MAE:      {cv_summary.get('ensemble_mae_mean', np.nan):.4f} ± {cv_summary.get('ensemble_mae_std', np.nan):.4f}")
                print(f"  Sum of Components MAE:   {cv_summary.get('sum_mae_mean', np.nan):.4f} ± {cv_summary.get('sum_mae_std', np.nan):.4f}")
                #print(f"  Ensemble Model RMSE:     {cv_summary.get('ensemble_rmse_mean', np.nan):.4f} ± {cv_summary.get('ensemble_rmse_std', np.nan):.4f}")
                print(f"  Sum of Components RMSE:  {cv_summary.get('sum_rmse_mean', np.nan):.4f} ± {cv_summary.get('sum_rmse_std', np.nan):.4f}")
                # -------------------------------------------
                print("-------------------------------------------------")
            else:
                print("\n交叉验证完成，但未返回预期的 'summary' 结果。")
        else:
             print("\n交叉验证未执行或未成功完成，无结果可展示。")
        print("="* (40 + len(" 交叉验证结果总结 ")))
        # ====================== 交叉验证结果打印结束 ======================
    except Exception as e:
        print(f"程序执行过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()




if __name__ == "__main__":
    main() 