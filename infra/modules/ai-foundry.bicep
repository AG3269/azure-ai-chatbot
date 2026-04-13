// ============================================================
// modules/ai-foundry.bicep
// Creates an Azure AI Foundry Hub workspace and a child
// project, then registers the OpenAI and Search services as
// connections so the project can consume them natively.
// ============================================================
param baseName string
param location string
param openAiAccountId string
param openAiEndpoint string
param searchServiceId string
param searchEndpoint string
param tags object

// --------------- AI Foundry Hub -----------------------------
// A Hub is the top-level organizational unit in AI Foundry.
resource hub 'Microsoft.MachineLearningServices/workspaces@2024-04-01' = {
  name: 'hub-${baseName}'
  location: location
  tags: tags
  kind: 'Hub' // Distinguishes this as an AI Foundry Hub (not a standard ML workspace)
  identity: {
    type: 'SystemAssigned' // Managed identity lets the hub authenticate to connected services
  }
  properties: {
    description: 'AI Foundry Hub for ${baseName}'
    friendlyName: 'Hub - ${baseName}'
    publicNetworkAccess: 'enabled'
  }
}

// --------------- AI Foundry Project -------------------------
// A Project is a child of the Hub, scoped to one team/use-case.
resource project 'Microsoft.MachineLearningServices/workspaces@2024-04-01' = {
  name: 'proj-${baseName}'
  location: location
  tags: tags
  kind: 'Project' // Child workspace linked to the hub
  identity: {
    type: 'SystemAssigned'
  }
  properties: {
    description: 'AI Chatbot project for ${baseName}'
    friendlyName: 'Chatbot Project - ${baseName}'
    hubResourceId: hub.id // Binds this project to the hub above
    publicNetworkAccess: 'enabled'
  }
}

// --------------- Connection: Azure OpenAI -------------------
// Registering OpenAI as a connection allows AI Foundry to
// route inference requests without re-specifying credentials.
resource openAiConnection 'Microsoft.MachineLearningServices/workspaces/connections@2024-04-01' = {
  parent: hub
  name: 'conn-openai'
  properties: {
    category: 'AzureOpenAI'
    target: openAiEndpoint
    authType: 'AAD' // Use Entra ID (AAD) — no stored keys
    isSharedToAll: true // Visible to all projects under this hub
    metadata: {
      ApiType: 'azure'
      ResourceId: openAiAccountId
    }
  }
}

// --------------- Connection: Azure AI Search ----------------
// Registering Search allows AI Foundry agents to perform
// grounded retrieval without additional configuration.
resource searchConnection 'Microsoft.MachineLearningServices/workspaces/connections@2024-04-01' = {
  parent: hub
  name: 'conn-search'
  properties: {
    category: 'CognitiveSearch'
    target: searchEndpoint
    authType: 'AAD'
    isSharedToAll: true
    metadata: {
      ApiType: 'azure'
      ResourceId: searchServiceId
    }
  }
}

// --------------- Outputs ------------------------------------
output projectName string = project.name
// Construct the standard AI Foundry project endpoint URL
output projectEndpoint string = 'https://${project.name}.api.azureml.ms'
