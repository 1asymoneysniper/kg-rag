import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.file.Path;
import java.util.Map;
import org.neo4j.dbms.api.DatabaseManagementServiceBuilder;

/** Test-only transport to a fresh, embedded Neo4j, one transaction per line. */
public class Embedded {
    public static void main(String[] args) throws Exception {
        var service = new DatabaseManagementServiceBuilder(Path.of(args[0])).build();
        var db = service.database("neo4j");
        var json = new ObjectMapper();
        var input = new BufferedReader(new InputStreamReader(System.in));
        try {
            String line;
            while ((line = input.readLine()) != null) {
                try (var tx = db.beginTx()) {
                    var request = json.readValue(line, Map.class);
                    var result = tx.execute((String) request.get("query"), (Map) request.get("params"));
                    var rows = result.stream().toList();
                    tx.commit();
                    System.out.println(json.writeValueAsString(rows));
                } catch (Exception error) {
                    System.out.println(json.writeValueAsString(error.toString()));
                }
            }
        } finally {
            service.shutdown();
        }
    }
}
