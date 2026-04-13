// ============================================================
// main.bicepparam — Default parameter values for main.bicep
// Override at deploy time with --parameters flag if needed.
// ============================================================
using './main.bicep'

param baseName = 'aichatbot'
param location = 'eastus2'
param openAiModelName = 'gpt-5.2-chat'
param openAiModelVersion = '2026-02-10'
param openAiCapacity = 30
param searchSku = 'basic'
param searchLocation = 'eastus'
param tags = {
  project: 'azure-ai-chatbot'
  environment: 'production'
  managedBy: 'bicep'
}
