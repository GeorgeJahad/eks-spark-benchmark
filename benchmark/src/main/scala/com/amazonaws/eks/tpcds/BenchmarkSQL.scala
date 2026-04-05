package com.amazonaws.eks.tpcds

import com.databricks.spark.sql.perf.Query
import com.databricks.spark.sql.perf.tpcds.{TPCDS, TPCDSTables}
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions._
import org.apache.spark.sql.functions.col
import org.apache.log4j.{Level, LogManager}
import org.apache.spark.sql.functions.{call_udf, col, count_distinct, explode, hex, lit, max, min, percentile_approx, when}
import scala.util.Try

object BenchmarkSQL {
  def main(args: Array[String]) {
    val tpcdsDataDir = args(0)
    val resultLocation = args(1)
    val dsdgenDir = args(2)
    val format = Try(args(3).toString).getOrElse("parquet")
    val scaleFactor = Try(args(4).toString).getOrElse("1")
    val iterations = args(5).toInt
    val optimizeQueries = Try(args(6).toBoolean).getOrElse(false)
    val filterQueries = Try(args(7).toString).getOrElse("")
    val onlyWarn = Try(args(8).toBoolean).getOrElse(false)
    val checkResult = Try(args(9).toBoolean).toOption.filter(identity) // Some(true) or None

    val databaseName = "tpcds_db"
    val timeout = 24*60*60

    println(s"DATA DIR is $tpcdsDataDir $checkResult")

    val spark = SparkSession
      .builder
      .appName(s"TPCDS SQL Benchmark $scaleFactor GB")
      .getOrCreate()

    if (onlyWarn) {
      println(s"Only WARN")
      LogManager.getLogger("org").setLevel(Level.WARN)
    }

    val tables = new TPCDSTables(spark.sqlContext,
      dsdgenDir = dsdgenDir,
      scaleFactor = scaleFactor,
      useDoubleForDecimal = false,
      useStringForDate = false)

    if (optimizeQueries) {
      Try {
        spark.sql(s"create database $databaseName")
      }
      tables.createExternalTables(tpcdsDataDir, format, databaseName, overwrite = true, discoverPartitions = true)
      tables.analyzeTables(databaseName, analyzeColumns = true)
      spark.conf.set("spark.sql.cbo.enabled", "true")
    } else {
      tables.createTemporaryTables(tpcdsDataDir, format)
    }

    val tpcds = new TPCDS(spark.sqlContext)

    var query_filter : Seq[String] = Seq()
    if (!filterQueries.isEmpty) {
      println(s"Running only queries: $filterQueries")
      query_filter = filterQueries.split(",").toSeq
    }

    val filtered_queries = query_filter match {
      case Seq() => tpcds.tpcds2_4Queries
      case _ => tpcds.tpcds2_4Queries.filter(q => query_filter.contains(q.name))
    }

    // apply checkResult mode to queries
    val queries = {
      filtered_queries.map {
        case q: Query => checkResult.map(_ => q.checkResult).getOrElse(q)
        case b => b
      }
    }

    // Start experiment
    val experiment = tpcds.runExperiment(
      queries,
      iterations = iterations,
      resultLocation = resultLocation,
      forkThread = true)

    experiment.waitForFinish(timeout)

    // Collect general results
    val resultPath = experiment.resultPath
    println(s"Reading result at $resultPath")
    val specificResultTable = spark.read.json(resultPath)
    specificResultTable.show()

    // Summarize results
    val result = specificResultTable
      .withColumn("result", explode(col("results")))
      .withColumn("executionSeconds", col("result.executionTime")/1000)
      .withColumn("queryName", col("result.name"))
      .withColumn("resultHash", hex(col("result.result")))
    val optionalResultHashColumn = checkResult.map(_ => "resultHash" :: Nil).getOrElse(Nil)
    val resultColumns = Seq("iteration", "queryName", "executionSeconds") ++ optionalResultHashColumn
    result.select(resultColumns.head, resultColumns.tail:_*).show()
    println(s"Final results at $resultPath")

    // add result hash aggregate if checkResult == true
    val resultHashAgg = when(count_distinct(col("resultHash")) === 1,
      call_udf("first_value", col("resultHash").cast("string"))
    ).otherwise(lit("HASH MISMATCH")).as("resultHash")
    val optionalResultHashAgg = checkResult.map(_ => resultHashAgg :: Nil).getOrElse(Nil)

    val aggResultColumns = Seq(
      percentile_approx(col("executionSeconds").cast("long"), lit(0.5), lit(1000000)).as('medianRuntimeSeconds),
      min(col("executionSeconds").cast("long")).as('minRuntimeSeconds),
      max(col("executionSeconds").cast("long")).as('maxRuntimeSeconds)
    ) ++ optionalResultHashAgg
    val aggResults = result.groupBy("queryName").agg(
      aggResultColumns.head, aggResultColumns.tail:_*
    ).orderBy(col("queryName"))
    aggResults.repartition(1).write.csv(s"$resultPath/summary.csv")
    aggResults.show(105)

    spark.stop()
  }
}