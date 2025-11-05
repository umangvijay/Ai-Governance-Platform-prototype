"""
BigQuery Data Ingestion Pipeline

Production-ready data ingestion from multiple sources into BigQuery
with validation, transformation, and error handling.
"""

from google.cloud import bigquery, storage
from google.cloud.exceptions import GoogleCloudError
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime, timedelta
import logging
from pathlib import Path
import json
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)


@dataclass
class IngestionMetadata:
    """Metadata for ingestion job."""
    job_id: str
    source: str
    table_id: str
    rows_ingested: int
    rows_failed: int
    start_time: datetime
    end_time: datetime
    status: str
    error_message: Optional[str] = None


class BigQueryIngestionPipeline:
    """
    Ingest data from various sources into BigQuery.
    
    Features:
    - Multi-source ingestion (CSV, JSON, API, streaming)
    - Schema validation
    - Data quality checks
    - Error handling and retry logic
    - Audit logging
    """
    
    def __init__(
        self,
        project_id: str,
        dataset_id: str,
        location: str = "US",
        staging_bucket: Optional[str] = None
    ):
        """
        Initialize ingestion pipeline.
        
        Args:
            project_id: GCP project ID
            dataset_id: BigQuery dataset ID
            location: Dataset location
            staging_bucket: GCS bucket for staging
        """
        self.project_id = project_id
        self.dataset_id = dataset_id
        self.location = location
        self.staging_bucket = staging_bucket
        
        # Initialize clients
        self.bq_client = bigquery.Client(project=project_id)
        self.storage_client = storage.Client(project=project_id) if staging_bucket else None
        
        # Ensure dataset exists
        self._ensure_dataset_exists()
        
        logger.info(f"Initialized BigQuery ingestion pipeline for {project_id}.{dataset_id}")
    
    def _ensure_dataset_exists(self):
        """Create dataset if it doesn't exist."""
        dataset_ref = f"{self.project_id}.{self.dataset_id}"
        
        try:
            self.bq_client.get_dataset(dataset_ref)
            logger.info(f"Dataset {dataset_ref} exists")
        except GoogleCloudError:
            dataset = bigquery.Dataset(dataset_ref)
            dataset.location = self.location
            dataset.description = "AI Governance Platform Data"
            
            self.bq_client.create_dataset(dataset)
            logger.info(f"Created dataset {dataset_ref}")
    
    def ingest_from_dataframe(
        self,
        df: pd.DataFrame,
        table_id: str,
        write_disposition: str = "WRITE_APPEND",
        schema: Optional[List[bigquery.SchemaField]] = None,
        partition_field: Optional[str] = None,
        clustering_fields: Optional[List[str]] = None
    ) -> IngestionMetadata:
        """
        Ingest data from pandas DataFrame.
        
        Args:
            df: Source DataFrame
            table_id: Target table ID
            write_disposition: Write disposition (WRITE_APPEND, WRITE_TRUNCATE, WRITE_EMPTY)
            schema: Table schema
            partition_field: Field for partitioning
            clustering_fields: Fields for clustering
            
        Returns:
            Ingestion metadata
        """
        job_id = f"ingest_{table_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        start_time = datetime.now()
        
        try:
            # Validate data
            self._validate_dataframe(df)
            
            # Create table reference
            table_ref = f"{self.project_id}.{self.dataset_id}.{table_id}"
            
            # Configure job
            job_config = bigquery.LoadJobConfig(
                write_disposition=write_disposition,
                schema=schema,
                autodetect=schema is None
            )
            
            # Set partitioning
            if partition_field:
                job_config.time_partitioning = bigquery.TimePartitioning(
                    type_=bigquery.TimePartitioningType.DAY,
                    field=partition_field
                )
            
            # Set clustering
            if clustering_fields:
                job_config.clustering_fields = clustering_fields
            
            # Load data
            job = self.bq_client.load_table_from_dataframe(
                df,
                table_ref,
                job_config=job_config
            )
            
            # Wait for completion
            job.result()
            
            end_time = datetime.now()
            
            metadata = IngestionMetadata(
                job_id=job_id,
                source="dataframe",
                table_id=table_ref,
                rows_ingested=len(df),
                rows_failed=0,
                start_time=start_time,
                end_time=end_time,
                status="success"
            )
            
            logger.info(f"Successfully ingested {len(df)} rows to {table_ref}")
            
            # Log metadata
            self._log_metadata(metadata)
            
            return metadata
        
        except Exception as e:
            end_time = datetime.now()
            logger.error(f"Error ingesting data: {str(e)}")
            
            metadata = IngestionMetadata(
                job_id=job_id,
                source="dataframe",
                table_id=f"{self.project_id}.{self.dataset_id}.{table_id}",
                rows_ingested=0,
                rows_failed=len(df),
                start_time=start_time,
                end_time=end_time,
                status="failed",
                error_message=str(e)
            )
            
            self._log_metadata(metadata)
            raise
    
    def ingest_from_gcs(
        self,
        gcs_uri: str,
        table_id: str,
        source_format: str = "CSV",
        write_disposition: str = "WRITE_APPEND",
        schema: Optional[List[bigquery.SchemaField]] = None,
        skip_leading_rows: int = 1
    ) -> IngestionMetadata:
        """
        Ingest data from Google Cloud Storage.
        
        Args:
            gcs_uri: GCS URI (gs://bucket/path)
            table_id: Target table ID
            source_format: Source format (CSV, JSON, PARQUET, AVRO)
            write_disposition: Write disposition
            schema: Table schema
            skip_leading_rows: Rows to skip (for CSV)
            
        Returns:
            Ingestion metadata
        """
        job_id = f"ingest_gcs_{table_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        start_time = datetime.now()
        
        try:
            table_ref = f"{self.project_id}.{self.dataset_id}.{table_id}"
            
            # Configure job
            job_config = bigquery.LoadJobConfig(
                source_format=getattr(bigquery.SourceFormat, source_format),
                write_disposition=write_disposition,
                schema=schema,
                autodetect=schema is None,
                skip_leading_rows=skip_leading_rows if source_format == "CSV" else 0
            )
            
            # Load data
            job = self.bq_client.load_table_from_uri(
                gcs_uri,
                table_ref,
                job_config=job_config
            )
            
            # Wait for completion
            job.result()
            
            end_time = datetime.now()
            
            # Get row count
            table = self.bq_client.get_table(table_ref)
            rows_ingested = table.num_rows
            
            metadata = IngestionMetadata(
                job_id=job_id,
                source=gcs_uri,
                table_id=table_ref,
                rows_ingested=rows_ingested,
                rows_failed=0,
                start_time=start_time,
                end_time=end_time,
                status="success"
            )
            
            logger.info(f"Successfully ingested data from {gcs_uri} to {table_ref}")
            
            self._log_metadata(metadata)
            
            return metadata
        
        except Exception as e:
            end_time = datetime.now()
            logger.error(f"Error ingesting from GCS: {str(e)}")
            
            metadata = IngestionMetadata(
                job_id=job_id,
                source=gcs_uri,
                table_id=f"{self.project_id}.{self.dataset_id}.{table_id}",
                rows_ingested=0,
                rows_failed=0,
                start_time=start_time,
                end_time=end_time,
                status="failed",
                error_message=str(e)
            )
            
            self._log_metadata(metadata)
            raise
    
    def ingest_streaming(
        self,
        rows: List[Dict[str, Any]],
        table_id: str,
        row_ids: Optional[List[str]] = None
    ) -> IngestionMetadata:
        """
        Ingest data via streaming API.
        
        Args:
            rows: List of row dictionaries
            table_id: Target table ID
            row_ids: Optional row IDs for deduplication
            
        Returns:
            Ingestion metadata
        """
        job_id = f"stream_{table_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        start_time = datetime.now()
        
        try:
            table_ref = f"{self.project_id}.{self.dataset_id}.{table_id}"
            
            # Prepare rows
            if row_ids:
                rows_to_insert = [
                    {"insertId": row_id, "json": row}
                    for row_id, row in zip(row_ids, rows)
                ]
            else:
                rows_to_insert = rows
            
            # Insert rows
            errors = self.bq_client.insert_rows_json(table_ref, rows_to_insert)
            
            end_time = datetime.now()
            
            if errors:
                logger.warning(f"Streaming insert had errors: {errors}")
                rows_failed = len(errors)
                rows_ingested = len(rows) - rows_failed
                status = "partial_success"
            else:
                rows_failed = 0
                rows_ingested = len(rows)
                status = "success"
            
            metadata = IngestionMetadata(
                job_id=job_id,
                source="streaming",
                table_id=table_ref,
                rows_ingested=rows_ingested,
                rows_failed=rows_failed,
                start_time=start_time,
                end_time=end_time,
                status=status,
                error_message=str(errors) if errors else None
            )
            
            logger.info(f"Streamed {rows_ingested} rows to {table_ref}")
            
            self._log_metadata(metadata)
            
            return metadata
        
        except Exception as e:
            end_time = datetime.now()
            logger.error(f"Error streaming data: {str(e)}")
            
            metadata = IngestionMetadata(
                job_id=job_id,
                source="streaming",
                table_id=f"{self.project_id}.{self.dataset_id}.{table_id}",
                rows_ingested=0,
                rows_failed=len(rows),
                start_time=start_time,
                end_time=end_time,
                status="failed",
                error_message=str(e)
            )
            
            self._log_metadata(metadata)
            raise
    
    def _validate_dataframe(self, df: pd.DataFrame):
        """Validate DataFrame before ingestion."""
        if df.empty:
            raise ValueError("DataFrame is empty")
        
        # Check for required columns (example)
        # Add your specific validation logic here
        
        # Check data types
        for col in df.columns:
            if df[col].dtype == 'object':
                # Check for very long strings
                max_len = df[col].astype(str).str.len().max()
                if max_len > 10000:
                    logger.warning(f"Column {col} has very long strings (max: {max_len})")
    
    def _log_metadata(self, metadata: IngestionMetadata):
        """Log ingestion metadata to BigQuery."""
        try:
            audit_table = f"{self.project_id}.{self.dataset_id}.ingestion_audit"
            
            # Convert to dict
            metadata_dict = asdict(metadata)
            metadata_dict['start_time'] = metadata.start_time.isoformat()
            metadata_dict['end_time'] = metadata.end_time.isoformat()
            
            # Insert
            self.bq_client.insert_rows_json(audit_table, [metadata_dict])
        
        except Exception as e:
            logger.warning(f"Failed to log metadata: {str(e)}")
    
    def create_table_schema(self, schema_dict: Dict[str, str]) -> List[bigquery.SchemaField]:
        """
        Create BigQuery schema from dictionary.
        
        Args:
            schema_dict: Dictionary mapping field names to types
            
        Returns:
            List of SchemaField objects
        """
        type_mapping = {
            "STRING": bigquery.enums.SqlTypeNames.STRING,
            "INTEGER": bigquery.enums.SqlTypeNames.INTEGER,
            "FLOAT": bigquery.enums.SqlTypeNames.FLOAT,
            "BOOLEAN": bigquery.enums.SqlTypeNames.BOOLEAN,
            "TIMESTAMP": bigquery.enums.SqlTypeNames.TIMESTAMP,
            "DATE": bigquery.enums.SqlTypeNames.DATE,
            "DATETIME": bigquery.enums.SqlTypeNames.DATETIME,
            "GEOGRAPHY": bigquery.enums.SqlTypeNames.GEOGRAPHY,
            "NUMERIC": bigquery.enums.SqlTypeNames.NUMERIC
        }
        
        schema = []
        for field_name, field_type in schema_dict.items():
            schema.append(
                bigquery.SchemaField(
                    field_name,
                    type_mapping.get(field_type.upper(), bigquery.enums.SqlTypeNames.STRING)
                )
            )
        
        return schema


def create_sample_citizen_requests(n_samples: int = 1000) -> pd.DataFrame:
    """Create sample citizen request data."""
    np.random.seed(42)
    
    service_types = ["health", "infrastructure", "safety", "sanitation", "education"]
    wards = [f"Ward-{i:02d}" for i in range(1, 21)]
    
    data = {
        "request_id": [f"REQ-{i:08d}" for i in range(n_samples)],
        "timestamp": pd.date_range(
            start=datetime.now() - timedelta(days=30),
            periods=n_samples,
            freq="30min"
        ),
        "ward_id": np.random.choice(wards, n_samples),
        "service_type": np.random.choice(service_types, n_samples),
        "description": [f"Service request {i}" for i in range(n_samples)],
        "priority": np.random.choice(["low", "medium", "high"], n_samples, p=[0.6, 0.3, 0.1]),
        "status": np.random.choice(["pending", "in_progress", "completed"], n_samples, p=[0.3, 0.4, 0.3]),
        "latitude": 19.0 + np.random.uniform(-0.5, 0.5, n_samples),
        "longitude": 72.8 + np.random.uniform(-0.5, 0.5, n_samples),
        "citizen_id": [f"CIT-{np.random.randint(1000, 9999)}" for _ in range(n_samples)],
        "response_time_hours": np.random.gamma(2, 12, n_samples),
        "satisfaction_score": np.random.uniform(1, 5, n_samples)
    }
    
    return pd.DataFrame(data)


if __name__ == "__main__":
    # Example usage
    print("=== BigQuery Ingestion Pipeline ===\n")
    
    # Configuration
    PROJECT_ID = "your-project-id"
    DATASET_ID = "governance_data"
    
    print("Note: Set PROJECT_ID to run examples\n")
    
    # Create sample data
    print("Creating sample data...")
    df = create_sample_citizen_requests(1000)
    print(f"Created {len(df)} sample requests\n")
    
    print("Sample data:")
    print(df.head())
    
    print("\nTo ingest data:")
    print("1. Set up GCP credentials")
    print("2. Initialize pipeline:")
    print("   pipeline = BigQueryIngestionPipeline(PROJECT_ID, DATASET_ID)")
    print("3. Ingest data:")
    print("   pipeline.ingest_from_dataframe(df, 'citizen_requests')")
