import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# =================================================================
# [CONFIG] 設定區域 - 請在執行前在此輸入你的檔案地址
# =================================================================
# 使用 r"" 可以確保 Windows 路徑格式正確
DATA_PATH = r"C:\Users\USER\Desktop\Machine Learning Applications in Education - Final Project\xAPI-Edu-Data.csv"

# =================================================================
# 0. Data Loading (資料載入)
# =================================================================
print("--- [Step 0] Loading Dataset ---")

if os.path.exists(DATA_PATH):
    df = pd.read_csv(DATA_PATH)
    print(f"✅ Success: Loaded {os.path.basename(DATA_PATH)}")
else:
    print(f"❌ Error: File not found at {DATA_PATH}")
    print("Please check your DATA_PATH setting at the top of the script.")
    exit()

# =================================================================
# 1. Exploratory Data Analysis (要求 4: 資料探索)
# =================================================================
print("\n--- [Step 1] Exploratory Data Analysis ---")
print(df.info())

# 視覺化：造訪資源 vs 成績 (Violin Plot)
plt.figure(figsize=(10, 6))
sns.violinplot(x='Class', y='VisITedResources', data=df, order=['L', 'M', 'H'], palette='Set2')
plt.title('Relationship between Resource Visits and Student Performance')
plt.show()

# =================================================================
# 2. Supervised Learning (要求 5: 監督式學習)
# =================================================================
print("\n--- [Step 2] Supervised Learning: Performance Prediction ---")
le = LabelEncoder()
df_ml = df.copy()

# 電腦不認識文字，將所有類別變數轉為數字
for col in df_ml.select_dtypes(include=['object']).columns:
    df_ml[col] = le.fit_transform(df_ml[col])

# 定義特徵 (X) 與 目標 (y)
X = df_ml.drop('Class', axis=1)
y = df_ml['Class']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 模型訓練：隨機森林
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
y_pred = rf_model.predict(X_test)

# 視覺化：混淆矩陣 (Confusion Matrix)
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
class_names = ['High', 'Low', 'Medium']
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix: Student Performance')
plt.show()

print(f"Model Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# =================================================================
# 3. Unsupervised Learning (要求 6: 非監督式學習)
# =================================================================
print("\n--- [Step 3] Unsupervised Learning: Student Behavior Segments ---")
features = ['raisedhands', 'VisITedResources', 'AnnouncementsView', 'Discussion']
X_cluster = df[features]

# K-means 聚類
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_cluster)

print(f"Silhouette Score: {silhouette_score(X_cluster, kmeans.labels_):.4f}")
print("\nCluster Behavior Means:")
print(df.groupby('Cluster')[features].mean())

# 視覺化：分群結果 (Scatter Plot)
plt.figure(figsize=(10, 6))
sns.scatterplot(x='raisedhands', y='VisITedResources', hue='Cluster', data=df, palette='viridis')
plt.title('K-means Clustering based on Behavior')
plt.show()