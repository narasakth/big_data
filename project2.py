from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import StringIndexer

# สร้าง SparkSession และปิด Log ที่รบกวนหน้าจอ
spark = SparkSession.builder.appName("Olist_Project2_RecSys").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

# ส่วนที่ 1: โหลดไฟล์และ Join ข้อมูล 3 ส่วนหลัก
df_orders = spark.read.csv("olist_orders_dataset.csv", header=True, inferSchema=True)
df_items = spark.read.csv("olist_order_items_dataset.csv", header=True, inferSchema=True)
df_reviews = spark.read.csv("olist_order_reviews_dataset.csv", header=True, inferSchema=True)

# Join ด้วย order_id และเลือกเฉพาะคอลัมน์ที่ต้องใช้: User, Item, Rating
df_joined = df_orders.join(df_items, "order_id") \
                     .join(df_reviews, "order_id") \
                     .select(
                         col("customer_id"), 
                         col("product_id"), 
                         col("review_score").cast("float").alias("review_score")
                     ) \
                     .dropna() # ตัดแถวที่มีค่าว่างทิ้งเพื่อป้องกัน Error

# ส่วนที่ 2: เตรียมข้อมูลให้พร้อมสำหรับโมเดล
# ALS รับค่าเป็นตัวเลขเท่านั้น จึงต้องแปลง customer_id เป็น userIndex
user_indexer = StringIndexer(inputCol="customer_id", outputCol="userIndex", handleInvalid="skip")
df_indexed = user_indexer.fit(df_joined).transform(df_joined)

# แปลง product_id เป็น itemIndex แทนที่ placeID
item_indexer = StringIndexer(inputCol="product_id", outputCol="itemIndex", handleInvalid="skip")
data = item_indexer.fit(df_indexed).transform(df_indexed)

# เก็บโมเดลของ User ไว้ใน user_indexer_model
user_indexer = StringIndexer(inputCol="customer_id", outputCol="userIndex", handleInvalid="skip")
user_indexer_model = user_indexer.fit(df_joined) 
df_indexed = user_indexer_model.transform(df_joined)

# เก็บโมเดลของ Item ไว้ใน item_indexer_model
item_indexer = StringIndexer(inputCol="product_id", outputCol="itemIndex", handleInvalid="skip")
item_indexer_model = item_indexer.fit(df_indexed)
data = item_indexer_model.transform(df_indexed)

# แบ่งข้อมูลสำหรับ Train 80% และ Test 20%
train, test = data.randomSplit([0.8, 0.2], seed=42)


# ส่วนที่ 3: Train ALS
als = ALS(
    userCol="userIndex", 
    itemCol="itemIndex",      # ใช้ Item เป็นรหัสสินค้าที่ถูกแปลงแล้ว
    ratingCol="review_score", # ใช้ Rating เป็นคะแนนรีวิวจากลูกค้า
    rank=10, 
    maxIter=10, 
    regParam=0.1,
    coldStartStrategy="drop"
)

# เริ่มการฝึกสอนโมเดล
print("Training ALS model...")
model = als.fit(train)

# ส่วนที่ 4: Evaluate (วัดความแม่นยำ)
pred_test = model.transform(test)
# วัดผลด้วย RMSE
evaluator = RegressionEvaluator(metricName="rmse",
                                labelCol="review_score",
                                predictionCol="prediction")
rmse = evaluator.evaluate(pred_test)
print(f"RMSE: {rmse:.4f}")

# ส่วนที่ 5: ใช้งานระบบ Recommend (แนะนำสินค้า)
print("\n--- ตัวอย่างการแนะนำสินค้า 5 ชิ้น ให้กับลูกค้าแต่ละคน ---")
# ให้โมเดลแนะนำสินค้า 5 อันดับแรกสำหรับ User ทุกคน
user_recs = model.recommendForAllUsers(5)
user_recs.show(5, truncate=False)

# ส่วนที่ 6: แปลงรหัสกลับเป็นข้อมูลจริง (Reverse Mapping)
from pyspark.sql.functions import explode
from pyspark.ml.feature import IndexToString


# 1. แตก Array ของ recommendations ออกมาเป็นรายบรรทัด
exploded_recs = user_recs.withColumn("rec", explode("recommendations")) \
    .select(
        col("userIndex"),
        col("rec.itemIndex").alias("itemIndex"),
        col("rec.rating").alias("predicted_rating")
    )

# 2. แปลง userIndex กลับเป็น customer_id (ดึง labels จาก user_indexer_model)
user_converter = IndexToString(inputCol="userIndex", outputCol="customer_id", labels=user_indexer_model.labels)
recs_with_user_id = user_converter.transform(exploded_recs)

# 3. แปลง itemIndex กลับเป็น product_id (ดึง labels จาก item_indexer_model)
item_converter = IndexToString(inputCol="itemIndex", outputCol="product_id", labels=item_indexer_model.labels)
recs_with_product_id = item_converter.transform(recs_with_user_id)

# 4. โหลดตารางสินค้ามา Join เพื่อดึงชื่อหมวดหมู่สินค้า
df_products = spark.read.csv("olist_products_dataset.csv", header=True, inferSchema=True)

# 5. Join และจัดหน้าตาตารางผลลัพธ์ให้สวยงาม
final_recs = recs_with_product_id.join(df_products, "product_id", "left") \
    .select(
        "customer_id", 
        "product_id", 
        "product_category_name", 
        "predicted_rating"
    ) \
    .orderBy("customer_id", col("predicted_rating").desc())

print("\n--- ผลลัพธ์การแนะนำสินค้า (รูปแบบพร้อมใช้งาน) ---")
final_recs.show(15, truncate=False)