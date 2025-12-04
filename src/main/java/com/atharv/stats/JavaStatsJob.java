package com.atharv.stats;

import org.apache.spark.sql.types.Metadata;
import org.apache.spark.sql.*;
import org.apache.spark.sql.api.java.UDF1;
import org.apache.spark.sql.types.DataTypes;
import org.apache.spark.ml.feature.StopWordsRemover;
import org.apache.spark.ml.feature.Tokenizer;
import static org.apache.spark.sql.functions.*;
import org.apache.spark.ml.feature.NGram;

import java.util.*;

public class JavaStatsJob {

    // --- HDFS Connection Properties ---
    // JDBC properties removed completely!
    private static final String HDFS_DATA_PATH = "hdfs://localhost:9000/user/atharv/twitter/input/training.1600000.processed.noemoticon.csv";
    private static final String HDFS_OUTPUT_DIR = "hdfs://localhost:9000/user/atharv/twitter/stats_output/";

    public static void main(String[] args) {
        // 1. Initialize Spark Session
        SparkSession spark = SparkSession.builder()
                .appName("SentimentEDAJob")
                .master("local[*]")
                .getOrCreate();

        // 2. Load the Sentiment140 Dataset
        Dataset<Row> rawData = spark.read()
                .option("header", "false")
                .csv(HDFS_DATA_PATH)
                .toDF("target", "id", "date", "flag", "user", "text");

        // --- Metric 1: Sentiment Distribution (Total Counts) ---
        calculateAndWriteCounts(spark, rawData);

        // --- Metric 2: Trending Words (Word Frequency) ---
        calculateAndWriteWordFrequency(spark, rawData);
        
        // --- NEW Metric 3: Temporal Analysis ---
    calculateAndWriteTemporalSentiment(spark, rawData);
    
    // --- NEW Metric 4: Bigram Analysis ---
    calculateAndWriteBigrams(spark, rawData);

        spark.stop();
        System.out.println("SUCCESS: Spark Stats Job Completed. Data written to HDFS.");
    }

    private static void calculateAndWriteCounts(SparkSession spark, Dataset<Row> data) {
        // Group by 'target' (0=Negative, 4=Positive) and count.
        Dataset<Row> countsDF = data.groupBy("target").count();
        
        String outputLocation = HDFS_OUTPUT_DIR + "sentiment_distribution";
        
        // Write the aggregate results to HDFS as JSON files
        countsDF.write().mode(SaveMode.Overwrite).json(outputLocation);
        
        System.out.println("SUCCESS: Wrote statistics for: total_sentiment_distribution to " + outputLocation);
    }
    
    
    // File: /home/atharv/projects/spark-stats-job/src/main/java/com/atharv/stats/JavaStatsJob.java

// ... inside JavaStatsJob class ...

private static void calculateAndWriteTemporalSentiment(SparkSession spark, Dataset<Row> data) {

    // 1. Parse Date and Clean Data
    // The date format in Sentiment140 is usually like "Sat May 16 23:58:15 UTC 2009".
    // Spark's to_date or date_format functions can parse this directly from the string.
    Dataset<Row> datedDF = data
            .withColumn("parsed_date", to_date(col("date"), "EEE MMM dd HH:mm:ss z yyyy"))
            // Filter only Positive (4) and Negative (0) sentiments
            .filter(col("target").isin("0", "4"));

    // 2. Aggregate by Week and Calculate Positive Count
    Dataset<Row> weeklySentiment = datedDF
            .groupBy(date_trunc("week", col("parsed_date")).alias("week_start"))
            .agg(
                count(col("target")).alias("total_count"),
                sum(when(col("target").equalTo("4"), 1).otherwise(0)).alias("positive_count")
            )
            // 3. Calculate Positive Percentage for the chart
            .withColumn("positive_percent", 
                (col("positive_count").cast("double").divide(col("total_count"))).multiply(100)
            )
            .sort(col("week_start").asc());

    String outputLocation = HDFS_OUTPUT_DIR + "weekly_sentiment_trend";

    // 4. Write to HDFS as JSON
    weeklySentiment.write().mode(SaveMode.Overwrite).json(outputLocation);

    System.out.println("SUCCESS: Wrote statistics for: weekly_sentiment_trend to " + outputLocation);
}

// File: /home/atharv/projects/spark-stats-job/src/main/java/com/atharv/stats/JavaStatsJob.java

// ... inside JavaStatsJob class ...

private static void calculateAndWriteBigrams(SparkSession spark, Dataset<Row> data) {

    // 1. Re-use Preprocessing (Tokenization and Stopword Removal)
    // Since the preprocessing steps are identical to word frequency, 
    // we replicate them here for simplicity in a standalone job.

    // Define Cleaning UDF (assumed already imported/defined)
    spark.udf().register("cleanText", (UDF1<String, String>) 
        (String s) -> s.replaceAll("[^a-zA-Z\\s]", "").toLowerCase(), 
        DataTypes.StringType);

    Dataset<Row> cleanedData = data.withColumn("cleaned_text", callUDF("cleanText", col("text")));

    Tokenizer tokenizer = new Tokenizer()
        .setInputCol("cleaned_text")
        .setOutputCol("words");

    Dataset<Row> tokenizedDF = tokenizer.transform(cleanedData);

    StopWordsRemover remover = new StopWordsRemover()
        .setInputCol("words")
        .setOutputCol("filtered_words");

    Dataset<Row> filteredDF = remover.transform(tokenizedDF);


    // 2. NGram Generation (n=2 for Bigrams)
    NGram ngram = new NGram()
        .setN(2) // Set n=2 for Bigrams
        .setInputCol("filtered_words")
        .setOutputCol("bigrams");

    Dataset<Row> bigramDF = ngram.transform(filteredDF);

    // 3. Explode Bigrams and Count Frequency
    Dataset<Row> bigramCounts = bigramDF.select(explode(col("bigrams")).alias("phrase"))
        .groupBy("phrase")
        .count()
        .sort(col("count").desc())
        .limit(20); // Limit to top 20, as many irrelevant ones remain

    String outputLocation = HDFS_OUTPUT_DIR + "top_bigrams";

    // 4. Write to HDFS as JSON
    bigramCounts.write().mode(SaveMode.Overwrite).json(outputLocation);

    System.out.println("SUCCESS: Wrote statistics for: top_bigrams to " + outputLocation);
}


    private static void calculateAndWriteWordFrequency(SparkSession spark, Dataset<Row> data) {
        // 1. Text Cleaning UDF: Remove punctuation, numbers, and convert to lowercase.
        UDF1<String, String> cleanTextUDF = (String s) -> s.replaceAll("[^a-zA-Z\\s]", "").toLowerCase();
        spark.udf().register("cleanText", cleanTextUDF, DataTypes.StringType);
        
        // Apply cleaning and tokenization
        Dataset<Row> cleanedData = data.withColumn("cleaned_text", callUDF("cleanText", col("text")));
        
        Tokenizer tokenizer = new Tokenizer()
                .setInputCol("cleaned_text")
                .setOutputCol("words");
        
        Dataset<Row> tokenizedDF = tokenizer.transform(cleanedData);

        // 2. Stopword Removal
        StopWordsRemover remover = new StopWordsRemover()
                .setInputCol("words")
                .setOutputCol("filtered_words");
        
        Dataset<Row> filteredDF = remover.transform(tokenizedDF);

        // 3. Explode words and calculate frequency (for trending words)
        Dataset<Row> wordCountsDF = filteredDF.select(explode(col("filtered_words")).alias("word"))
                .filter(col("word").notEqual("")) // Remove empty strings
                .groupBy("word")
                .count()
                .sort(col("count").desc())
                .limit(50); // Get Top 50 words
        
        String outputLocation = HDFS_OUTPUT_DIR + "top_trending_words";

        // Write the aggregate results to HDFS as JSON files
        wordCountsDF.write().mode(SaveMode.Overwrite).json(outputLocation);
        
        System.out.println("SUCCESS: Wrote statistics for: top_trending_words to " + outputLocation);
    }
    
    // Removed the entire writeToJdbc method.
}
