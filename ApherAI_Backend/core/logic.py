import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer # ضروري لتفعيل IterativeImputer
from sklearn.impute import IterativeImputer
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

class DataProcessor:
    def __init__(self, df):
        # التأكد من العمل على نسخة من البيانات لتجنب التحذيرات
        self.df = df.copy()

    def apply_imputation(self, column_name, method):
        """
        تطبيق طرق التعبئة المتقدمة بناءً على اختيار المستخدم في الواجهة
        """
        # إذا كان العمود غير موجود أو لا يحتوي على قيم مفقودة، نرجعه كما هو
        if column_name not in self.df.columns or self.df[column_name].isnull().sum() == 0:
            return self.df

        # تجهيز مصفوفة الميزات (Features) باستخدام الأعمدة العددية فقط للمساعدة في التنبؤ
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        other_numeric_cols = [c for c in numeric_cols if c != column_name]

        # 1. الطرق الإحصائية البسيطة (تصحيح منطق الأسماء)
        if method in ['mean', 'median', 'most_frequent', 'constant_0']:
            # تحديد الاستراتيجية بشكل صريح لتجنب خطأ تكرار الكلمات
            if method == 'most_frequent':
                strategy = 'most_frequent'
            elif method == 'constant_0':
                strategy = 'constant'
            else:
                strategy = method # لـ mean و median
            
            fill_val = 0 if method == 'constant_0' else None
            imputer = SimpleImputer(strategy=strategy, fill_value=fill_val)
            self.df[[column_name]] = imputer.fit_transform(self.df[[column_name]])

        # 2. تعبئة KNN (K-Nearest Neighbors)
        elif method == 'knn_imputer':
            imputer = KNNImputer(n_neighbors=5)
            self.df[numeric_cols] = imputer.fit_transform(self.df[numeric_cols])

        # 3. Iterative Imputer (MICE)
        elif method == 'iterative_imputer' or method == 'mice':
            imputer = IterativeImputer(max_iter=10, random_state=42)
            self.df[numeric_cols] = imputer.fit_transform(self.df[numeric_cols])

        # 4. XGBoost Imputation
        elif method == 'xgboost':
            mask = self.df[column_name].isnull()
            train_df = self.df[~mask]
            test_df = self.df[mask]
            
            if not train_df.empty and len(other_numeric_cols) > 0:
                X_train = train_df[other_numeric_cols].fillna(train_df[other_numeric_cols].mean())
                y_train = train_df[column_name]
                X_test = test_df[other_numeric_cols].fillna(train_df[other_numeric_cols].mean())
                
                model = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
                model.fit(X_train, y_train)
                self.df.loc[mask, column_name] = model.predict(X_test)

        # 5. Random Forest Imputer
        elif method == 'random_forest':
            mask = self.df[column_name].isnull()
            if not self.df[~mask].empty and len(other_numeric_cols) > 0:
                X_train = self.df.loc[~mask, other_numeric_cols].fillna(self.df[other_numeric_cols].mean())
                y_train = self.df.loc[~mask, column_name]
                X_test = self.df.loc[mask, other_numeric_cols].fillna(self.df[other_numeric_cols].mean())
                
                model = RandomForestRegressor(n_estimators=100, random_state=42)
                model.fit(X_train, y_train)
                self.df.loc[mask, column_name] = model.predict(X_test)

        return self.df