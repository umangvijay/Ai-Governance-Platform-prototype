# Terraform Configuration for AI Governance Platform
# Deploys complete infrastructure on Google Cloud Platform

terraform {
  required_version = ">= 1.0"
  
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 5.0"
    }
  }
  
  backend "gcs" {
    bucket = "ai-governance-terraform-state"
    prefix = "terraform/state"
  }
}

# Provider Configuration
provider "google" {
  project = var.project_id
  region  = var.region
}

# Variables
variable "project_id" {
  description = "GCP Project ID"
  type        = string
}

variable "region" {
  description = "GCP Region"
  type        = string
  default     = "us-central1"
}

variable "environment" {
  description = "Environment (dev/staging/prod)"
  type        = string
  default     = "prod"
}

# BigQuery Dataset
resource "google_bigquery_dataset" "governance_data" {
  dataset_id    = "governance_data"
  friendly_name = "AI Governance Platform Data"
  description   = "Central data warehouse for governance platform"
  location      = "US"
  
  labels = {
    environment = var.environment
    managed_by  = "terraform"
  }
  
  access {
    role          = "OWNER"
    user_by_email = google_service_account.ml_service_account.email
  }
}

# Cloud Storage Buckets
resource "google_storage_bucket" "ml_artifacts" {
  name          = "${var.project_id}-ml-artifacts"
  location      = var.region
  force_destroy = false
  
  uniform_bucket_level_access = true
  
  versioning {
    enabled = true
  }
  
  lifecycle_rule {
    condition {
      age = 90
    }
    action {
      type = "Delete"
    }
  }
  
  labels = {
    environment = var.environment
    purpose     = "ml-artifacts"
  }
}

resource "google_storage_bucket" "data_lake" {
  name          = "${var.project_id}-data-lake"
  location      = var.region
  force_destroy = false
  
  uniform_bucket_level_access = true
  
  lifecycle_rule {
    condition {
      age = 365
    }
    action {
      type          = "SetStorageClass"
      storage_class = "COLDLINE"
    }
  }
}

# Service Account
resource "google_service_account" "ml_service_account" {
  account_id   = "ai-governance-ml-sa"
  display_name = "AI Governance ML Service Account"
  description  = "Service account for ML workloads"
}

# IAM Roles
resource "google_project_iam_member" "ml_sa_bigquery" {
  project = var.project_id
  role    = "roles/bigquery.dataEditor"
  member  = "serviceAccount:${google_service_account.ml_service_account.email}"
}

resource "google_project_iam_member" "ml_sa_storage" {
  project = var.project_id
  role    = "roles/storage.objectAdmin"
  member  = "serviceAccount:${google_service_account.ml_service_account.email}"
}

resource "google_project_iam_member" "ml_sa_vertex" {
  project = var.project_id
  role    = "roles/aiplatform.user"
  member  = "serviceAccount:${google_service_account.ml_service_account.email}"
}

# Vertex AI Workbench Instance
resource "google_notebooks_instance" "ml_workbench" {
  name         = "ai-governance-workbench"
  location     = "${var.region}-a"
  machine_type = "n1-standard-8"
  
  vm_image {
    project      = "deeplearning-platform-release"
    image_family = "tf-latest-gpu"
  }
  
  accelerator_config {
    type       = "NVIDIA_TESLA_T4"
    core_count = 1
  }
  
  install_gpu_driver = true
  
  service_account = google_service_account.ml_service_account.email
  
  labels = {
    environment = var.environment
    purpose     = "ml-development"
  }
}

# Cloud Run Service for API
resource "google_cloud_run_service" "api" {
  name     = "ai-governance-api"
  location = var.region
  
  template {
    spec {
      service_account_name = google_service_account.ml_service_account.email
      
      containers {
        image = "gcr.io/${var.project_id}/ai-governance-api:latest"
        
        ports {
          container_port = 8000
        }
        
        resources {
          limits = {
            cpu    = "2"
            memory = "4Gi"
          }
        }
        
        env {
          name  = "PROJECT_ID"
          value = var.project_id
        }
        
        env {
          name  = "ENVIRONMENT"
          value = var.environment
        }
      }
    }
    
    metadata {
      annotations = {
        "autoscaling.knative.dev/maxScale" = "100"
        "autoscaling.knative.dev/minScale" = "1"
      }
    }
  }
  
  traffic {
    percent         = 100
    latest_revision = true
  }
}

# Cloud Run IAM
resource "google_cloud_run_service_iam_member" "api_public" {
  service  = google_cloud_run_service.api.name
  location = google_cloud_run_service.api.location
  role     = "roles/run.invoker"
  member   = "allUsers"
}

# Vertex AI Model Registry
resource "google_vertex_ai_endpoint" "model_endpoint" {
  name         = "ai-governance-endpoint"
  display_name = "AI Governance Model Endpoint"
  location     = var.region
  
  labels = {
    environment = var.environment
  }
}

# Cloud Monitoring Alert Policy
resource "google_monitoring_alert_policy" "high_error_rate" {
  display_name = "High API Error Rate"
  combiner     = "OR"
  
  conditions {
    display_name = "Error rate > 5%"
    
    condition_threshold {
      filter          = "resource.type=\"cloud_run_revision\" AND metric.type=\"run.googleapis.com/request_count\" AND metric.label.response_code_class=\"5xx\""
      duration        = "300s"
      comparison      = "COMPARISON_GT"
      threshold_value = 0.05
      
      aggregations {
        alignment_period   = "60s"
        per_series_aligner = "ALIGN_RATE"
      }
    }
  }
  
  notification_channels = [google_monitoring_notification_channel.email.id]
}

# Notification Channel
resource "google_monitoring_notification_channel" "email" {
  display_name = "AI Team Email"
  type         = "email"
  
  labels = {
    email_address = "ai-team@maharashtra.gov.in"
  }
}

# VPC Network
resource "google_compute_network" "vpc" {
  name                    = "ai-governance-vpc"
  auto_create_subnetworks = false
}

resource "google_compute_subnetwork" "subnet" {
  name          = "ai-governance-subnet"
  ip_cidr_range = "10.0.0.0/24"
  region        = var.region
  network       = google_compute_network.vpc.id
  
  private_ip_google_access = true
}

# Cloud SQL (PostgreSQL)
resource "google_sql_database_instance" "postgres" {
  name             = "ai-governance-db"
  database_version = "POSTGRES_15"
  region           = var.region
  
  settings {
    tier = "db-custom-2-7680"
    
    backup_configuration {
      enabled    = true
      start_time = "03:00"
    }
    
    ip_configuration {
      ipv4_enabled    = false
      private_network = google_compute_network.vpc.id
    }
    
    database_flags {
      name  = "max_connections"
      value = "100"
    }
  }
  
  deletion_protection = true
}

# Outputs
output "api_url" {
  description = "Cloud Run API URL"
  value       = google_cloud_run_service.api.status[0].url
}

output "bigquery_dataset" {
  description = "BigQuery dataset ID"
  value       = google_bigquery_dataset.governance_data.dataset_id
}

output "ml_bucket" {
  description = "ML artifacts bucket"
  value       = google_storage_bucket.ml_artifacts.url
}

output "vertex_endpoint" {
  description = "Vertex AI endpoint name"
  value       = google_vertex_ai_endpoint.model_endpoint.name
}
