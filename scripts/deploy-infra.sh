#!/usr/bin/env bash
# ==============================================================================
# scripts/deploy-infra.sh
# One-command deployment of all Azure infrastructure defined in infra/main.bicep.
#
# Usage:
#   ./scripts/deploy-infra.sh [--base-name <name>] [--location <region>]
#
# Prerequisites:
#   - Azure CLI installed and authenticated (az login)
#   - Contributor role on the target subscription
# ==============================================================================
set -euo pipefail

# ── Defaults (match main.bicepparam) ──────────────────────────────────────────
BASE_NAME="aichatbot"
LOCATION="eastus2"
DEPLOYMENT_NAME="deploy-ai-chatbot-$(date +%Y%m%d%H%M%S)"

# ── Argument Parsing ──────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
  case "$1" in
    --base-name)
      BASE_NAME="$2"; shift 2 ;;
    --location)
      LOCATION="$2"; shift 2 ;;
    *)
      echo "Unknown argument: $1" >&2
      echo "Usage: $0 [--base-name <name>] [--location <region>]" >&2
      exit 1 ;;
  esac
done

# ── Resolve paths relative to repo root ───────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BICEP_FILE="${REPO_ROOT}/infra/main.bicep"
PARAM_FILE="${REPO_ROOT}/infra/main.bicepparam"

echo "============================================================"
echo "  Azure AI Chatbot — Infrastructure Deployment"
echo "  Base name : ${BASE_NAME}"
echo "  Location  : ${LOCATION}"
echo "  Deployment: ${DEPLOYMENT_NAME}"
echo "============================================================"

# ── Verify az CLI is logged in ────────────────────────────────────────────────
echo ""
# 4. (Optional) Create the resource group first if it doesn't exist
echo "[0/3] Ensuring resource group rg-${BASE_NAME} exists..."
az group create --name "rg-${BASE_NAME}" --location "${LOCATION}" --output none
echo ""
az account show --output table
echo ""

# ── Deploy subscription-scoped Bicep ─────────────────────────────────────────
echo "[2/3] Deploying infrastructure (this may take 5-10 minutes)..."
az deployment group create \
  --name "${DEPLOYMENT_NAME}" \
  --resource-group "rg-${BASE_NAME}" \
  --template-file "${BICEP_FILE}" \
  --parameters "${PARAM_FILE}" \
  --parameters baseName="${BASE_NAME}" location="${LOCATION}" \
  --output table

# ── Print outputs ─────────────────────────────────────────────────────────────
echo ""
echo "[3/3] Deployment complete. Outputs:"
az deployment group show \
  --name "${DEPLOYMENT_NAME}" \
  --resource-group "rg-${BASE_NAME}" \
  --query "properties.outputs" \
  --output table

echo ""
echo "Next step: run './scripts/post-deploy.sh --deployment-name ${DEPLOYMENT_NAME} --resource-group rg-${BASE_NAME}'"
