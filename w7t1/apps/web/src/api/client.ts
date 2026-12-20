// Клиент API сгенерирован из openapi/openapi.yaml. Здесь только экспорт и переиспользование типов:
// запросы и ответы руками не описаны — они приехали из контракта. Адрес сервера задаёт runtime.ts.
export { ask, chat, confirmChat, getCourseMap, getHealth, listNotes, listTools } from './generated/sdk.gen';
export type {
  Answer,
  AskRequest,
  ChatRequest,
  ChatResponse,
  ConfirmRequest,
  CourseMap,
  MapEdge,
  MapNode,
  Health,
  Note,
  PendingAction,
  Source,
  Tool,
  ToolCall,
} from './generated/types.gen';
