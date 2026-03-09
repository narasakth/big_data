from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, sum, avg, desc, round

# 1. สร้าง SparkSession
spark = SparkSession.builder.appName("Olist_Project1_EDA").getOrCreate()

# 2. ปิดการแสดงผล INFO Logs
spark.sparkContext.setLogLevel("ERROR")

# 3. โหลดไฟล์ข้อมูลทั้งหมดในโฟลเดอร์ PROJECT1
df_customers = spark.read.csv("olist_customers_dataset.csv", header=True, inferSchema=True)
df_geo = spark.read.csv("olist_geolocation_dataset.csv", header=True, inferSchema=True)
df_payments = spark.read.csv("olist_order_payments_dataset.csv", header=True, inferSchema=True)
df_sellers = spark.read.csv("olist_sellers_dataset.csv", header=True, inferSchema=True)
df_orders = spark.read.csv("olist_orders_dataset.csv", header=True, inferSchema=True)

# 1.1 หาวิธีจ่ายเงินยอดฮิต (เรียงตามจำนวนครั้งที่ใช้งาน และยอดเงินรวม)
payment_type_analysis = df_payments.groupBy("payment_type") \
    .agg(
        count("order_id").alias("total_transactions"),
        round(sum("payment_value"), 2).alias("total_revenue")
    ) \
    .orderBy(desc("total_transactions"))

print("--- วิธีการชำระเงินยอดนิยม ---")
payment_type_analysis.show()

# 1.2 วิเคราะห์การผ่อนชำระ (Installments) กับมูลค่าการซื้อเฉลี่ย
installment_analysis = df_payments.filter(col("payment_installments") >= 1) \
    .groupBy("payment_installments") \
    .agg(
        count("order_id").alias("transaction_count"),
        round(avg("payment_value"), 2).alias("avg_payment_value")
    ) \
    .orderBy("payment_installments")

print("--- ความสัมพันธ์ระหว่างจำนวนงวดผ่อนชำระกับมูลค่าเฉลี่ย ---")
installment_analysis.show(25)



# 2.1 รัฐที่มีลูกค้าเยอะที่สุด 10 อันดับแรก
top_customer_states = df_customers.groupBy("customer_state") \
    .agg(count("customer_id").alias("total_customers")) \
    .orderBy(desc("total_customers")) \
    .limit(10)

print("--- 10 อันดับรัฐที่มีลูกค้ามากที่สุด ---")
top_customer_states.show()

# 2.2 รัฐที่มีผู้ขายเยอะที่สุด 10 อันดับแรก
top_seller_states = df_sellers.groupBy("seller_state") \
    .agg(count("seller_id").alias("total_sellers")) \
    .orderBy(desc("total_sellers")) \
    .limit(10)

top_seller_states.show()
print("--- 10 อันดับรัฐที่มีผู้ขายมากที่สุด ---")

# ต้อง Drop Duplicates รหัสไปรษณีย์ก่อน เพราะพิกัดในตาราง Geo มีข้อมูลซ้ำเยอะมาก
df_geo_unique = df_geo.dropDuplicates(["geolocation_zip_code_prefix"])

# Join พิกัดเข้ากับข้อมูลลูกค้า
customer_with_geo = df_customers.join(
    df_geo_unique,
    df_customers.customer_zip_code_prefix == df_geo_unique.geolocation_zip_code_prefix,
    "left"
).select("customer_id", "customer_city", "customer_state", "geolocation_lat", "geolocation_lng")



# 3.1 Join ข้อมูล: Payments -> Orders -> Customers
customer_spending_df = df_payments.join(df_orders, "order_id") \
                                  .join(df_customers, "customer_id")

# 3.2 หาค่าเฉลี่ยและยอดรวมการใช้จ่ายของคนในแต่ละรัฐ
spending_by_state = customer_spending_df.groupBy("customer_state") \
    .agg(
        count("order_id").alias("total_orders"),
        round(avg("payment_value"), 2).alias("avg_spending_per_order"),
        round(sum("payment_value"), 2).alias("total_revenue")
    ) \
    .orderBy(desc("avg_spending_per_order"))

print("--- พฤติกรรมการใช้จ่ายของลูกค้าแบ่งตามรัฐ ---")
spending_by_state.show(10)