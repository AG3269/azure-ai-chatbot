// ============================================================
// main.bicep — Resource-group-scoped orchestrator
// Deploy with: az deployment group create
// ============================================================
targetScope = 'resourceGroup'

// --------------- Parameters ---------------------------------
@description('Base name used as prefix for every resource.')
param baseName string

@description('Azure region for all resources.')
param location string = 'eastus2'

@description('Azure OpenAI model name to deploy.')
param openAiModelName string = 'gpt-5.2-chat'

@description('Azure OpenAI model version.')
param openAiModelVersion string = '2026-02-10'

@description('Tokens-per-minute capacity (thousands) for the OpenAI deployment.')
param openAiCapacity int = 30

@description('Azure AI Search SKU.')
@allowed(['basic', 'standard', 'standard2'])
param searchSku string = 'basic'

@description('Azure region for AI Search (may differ from main location if capacity is limited).')
param searchLocation string = 'eastus'

@description('Resource tags applied to every resource.')
param tags object = {
  project: 'azure-ai-chatbot'
  managedBy: 'bicep'
}

// --------------- Key Vault ----------------------------------
// Deployed first so other modules can store secrets inside it.
module keyVault 'modules/keyvault.bicep' = {
  name: 'deploy-keyvault'
  params: {
    baseName: baseName
    location: location
    tags: tags
  }
}

// --------------- Azure OpenAI -------------------------------
module openAi 'modules/openai.bicep' = {
  name: 'deploy-openai'
  params: {
    baseName: baseName
    location: location
    modelName: openAiModelName
    modelVersion: openAiModelVersion
    capacity: openAiCapacity
    keyVaultName: keyVault.outputs.vaultName
    tags: tags
  }
}

// --------------- Azure AI Search ----------------------------
module search 'modules/search.bicep' = {
  name: 'deploy-search'
  params: {
    baseName: baseName
    location: searchLocation
    sku: searchSku
    keyVaultName: keyVault.outputs.vaultName
    tags: tags
  }
}

// --------------- Content Safety (Prompt Shield) -------------
module contentSafety 'modules/content-safety.bicep' = {
  name: 'deploy-content-safety'
  params: {
    baseName: baseName
    location: location
    keyVaultName: keyVault.outputs.vaultName
    tags: tags
  }
}

// --------------- AI Foundry Hub + Project -------------------
module aiFoundry 'modules/ai-foundry.bicep' = {
  name: 'deploy-ai-foundry'
  params: {
    baseName: baseName
    location: location
    openAiAccountId: openAi.outputs.accountId
    openAiEndpoint: openAi.outputs.endpoint
    searchServiceId: search.outputs.serviceId
    searchEndpoint: search.outputs.endpoint
    tags: tags
  }
}

// --------------- Outputs ------------------------------------
output resourceGroupName string = resourceGroup().name

output keyVaultName string = keyVault.outputs.vaultName
output keyVaultUri string = keyVault.outputs.vaultUri

output openAiAccountId string = openAi.outputs.accountId
output openAiEndpoint string = openAi.outputs.endpoint
output openAiDeploymentName string = openAi.outputs.deploymentName

output searchServiceId string = search.outputs.serviceId
output searchEndpoint string = search.outputs.endpoint
output searchIndexName string = search.outputs.indexName

output contentSafetyEndpoint string = contentSafety.outputs.endpoint
output contentSafetyAccountId string = contentSafety.outputs.accountId

output aiFoundryProjectName string = aiFoundry.outputs.projectName
output aiFoundryProjectEndpoint string = aiFoundry.outputs.projectEndpoint
